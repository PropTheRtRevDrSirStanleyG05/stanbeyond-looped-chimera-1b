"""OARS-KV: mixed-precision KV quantization, output-aware ranking."""
import numpy as np
def ers_rank(keys, queries):
    # output-aware: channel importance weighted by query magnitude
    return np.abs(keys).mean(0)*np.abs(queries).mean(0)
def oars_mask(keys, queries, frac_4bit=0.1):
    scores=ers_rank(keys,queries)
    k=max(1,int(len(scores)*frac_4bit))
    mask=np.zeros(len(scores),bool); mask[np.argsort(scores)[-k:]]=True
    return mask
def quantize_kv(keys, mask):
    out=np.empty_like(keys,dtype=float)
    for bits,sel in [(4,mask),(2,~mask)]:
        if sel.any():
            scale=np.abs(keys[:,sel]).max()/(2**(bits-1)-1)+1e-8
            out[:,sel]=np.round(keys[:,sel]/scale).clip(-2**(bits-1),2**(bits-1)-1)*scale
    return out
