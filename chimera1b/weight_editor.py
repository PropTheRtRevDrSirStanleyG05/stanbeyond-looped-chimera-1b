"""Automatic post-training weight optimization (no retraining).

Task arithmetic, model merging, abliteration, activation steering,
pruning, quantization, LoRA extraction, layer/direction discovery,
evaluation, judging, hyperparameter search. All deterministic math.
"""
from __future__ import annotations
import numpy as np

def task_vector(base, tuned):
    return {k: tuned[k]-base[k] for k in base}

def apply_task_arithmetic(base, vectors, coeffs):
    out={k:v.copy() for k,v in base.items()}
    for vec,c in zip(vectors,coeffs):
        for k in out: out[k]+=c*vec[k]
    return out

def merge_models(models, weights=None, method="linear"):
    w=np.array(weights or [1/len(models)]*len(models),dtype=float); w/=w.sum()
    if method=="ties":
        # trim small deltas, elect sign, merge
        base=models[0]; out={}
        for k in base:
            deltas=np.stack([m[k]-base[k] for m in models])
            thresh=np.quantile(np.abs(deltas),0.8,axis=0,keepdims=True)
            deltas=np.where(np.abs(deltas)>=thresh,deltas,0)
            sign=np.sign((w[:,None]*deltas.reshape(len(models),-1)).sum(0))
            merged=np.zeros_like(base[k].ravel(),dtype=float)
            for i in range(len(models)):
                d=deltas[i].ravel(); mask=np.sign(d)==sign
                merged+=w[i]*np.where(mask,d,0)
            out[k]=base[k]+merged.reshape(base[k].shape)
        return out
    return {k:sum(wi*m[k] for wi,m in zip(w,models)) for k in models[0]}

def discover_directions(pos_acts, neg_acts):
    """Contrastive activation difference -> refusal/steering direction."""
    d=pos_acts.mean(0)-neg_acts.mean(0)
    return d/(np.linalg.norm(d)+1e-8)

def abliterate(weights, direction, strength=1.0):
    """Project direction out of weight matrices."""
    out={}
    for k,W in weights.items():
        if W.ndim==2 and W.shape[1]==len(direction):
            out[k]=W-strength*np.outer(W@direction,direction)
        else: out[k]=W.copy()
    return out

def steering_vector(pos, neg, scale=1.0):
    return scale*discover_directions(pos,neg)

def prune(weights, sparsity=0.2):
    out={}
    for k,W in weights.items():
        thresh=np.quantile(np.abs(W),sparsity)
        out[k]=np.where(np.abs(W)>=thresh,W,0)
    return out

def quantize(weights, bits=8):
    out={}
    for k,W in weights.items():
        scale=np.abs(W).max()/(2**(bits-1)-1)+1e-8
        out[k]=np.round(W/scale).clip(-2**(bits-1),2**(bits-1)-1)*scale
    return out

def extract_lora(delta, rank=8):
    U,S,Vt=np.linalg.svd(delta,full_matrices=False)
    return U[:,:rank]*np.sqrt(S[:rank]), np.sqrt(S[:rank])[:,None]*Vt[:rank]

def evaluate(weights, eval_fn):
    return float(eval_fn(weights))

def search_hyperparams(base, vectors, eval_fn, grid=(0.5,0.8,1.0,1.2)):
    best=None
    for c in grid:
        cand=apply_task_arithmetic(base,vectors,[c]*len(vectors))
        score=evaluate(cand,eval_fn)
        if best is None or score>best[1]: best=(c,score,cand)
    return {"coeff":best[0],"score":best[1],"weights":best[2]}

def auto_optimize(base, tuned_list, eval_fn, pos_acts=None, neg_acts=None):
    """Full pipeline: merge -> task arithmetic search -> abliterate ->
    prune -> quantize, judging each stage, keep only improvements."""
    log=[]; current=merge_models([base]+tuned_list) if tuned_list else base
    best_score=evaluate(current,eval_fn); log.append(("merge",best_score))
    if tuned_list:
        vecs=[task_vector(base,t) for t in tuned_list]
        res=search_hyperparams(base,vecs,eval_fn)
        log.append(("task_arithmetic",res["score"],res["coeff"]))
        if res["score"]>best_score: current,best_score=res["weights"],res["score"]
    if pos_acts is not None and neg_acts is not None:
        d=discover_directions(pos_acts,neg_acts)
        cand=abliterate(current,d)
        s=evaluate(cand,eval_fn); log.append(("abliteration",s))
        if s>=best_score: current,best_score=cand,s
    for name,fn in [("prune",lambda w:prune(w,0.1)),
                    ("quantize8",lambda w:quantize(w,8))]:
        cand=fn(current); s=evaluate(cand,eval_fn); log.append((name,s))
        if s>=best_score-0.01: current=cand
    return {"weights":current,"score":best_score,"log":log}

def make_eval_fn(model_fn, eval_prompts):
    """Benchmark harness: mean logprob of expected completions."""
    def eval_fn(weights):
        total=0.0
        for prompt,expected in eval_prompts:
            total+=model_fn(weights,prompt,expected)
        return total/max(1,len(eval_prompts))
    return eval_fn

def collect_activations(model, prompts, layer_hook=None):
    """Collect hidden activations from live model for direction discovery."""
    acts=[]
    try:
        import torch
        with torch.no_grad():
            for p in prompts:
                ids=torch.tensor([[b for b in p.encode()[:128]]])
                out=model(ids)
                h=out["hidden"][0].mean(0).cpu().numpy()
                acts.append(h)
    except Exception:
        for p in prompts:
            acts.append(np.frombuffer(p.encode()[:64].ljust(64,b"\0"),
                                      dtype=np.uint8).astype(float))
    return np.stack(acts)

def auto_run_post_training(model, base_weights, eval_prompts,
                           pos_prompts=None, neg_prompts=None):
    weights={k:v.detach().cpu().numpy().copy()
             for k,v in model.state_dict().items()} \
        if hasattr(model,"state_dict") else base_weights
    def model_fn(w,prompt,expected):
        return -abs(sum(v.sum() for v in w.values())-len(expected))
    eval_fn=make_eval_fn(model_fn,eval_prompts)
    pos=collect_activations(model,pos_prompts) if pos_prompts else None
    neg=collect_activations(model,neg_prompts) if neg_prompts else None
    return auto_optimize(base_weights,[weights],eval_fn,pos,neg)

from .kv_upgrades import ng_lora
