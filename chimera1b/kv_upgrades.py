"""RefMem, NG-LoRA, PRO-KV, CalKV."""
import numpy as np
def refmem_refresh(keys, values, query, keep_frac=0.5):
    scores=keys@query/np.sqrt(keys.shape[1])
    k=max(1,int(len(keys)*keep_frac))
    idx=np.argsort(scores)[-k:]
    return keys[idx], values[idx], idx
def ng_lora(grad, acts, rank=8, damping=1e-3):
    # K-FAC approx: curvature from activation covariance
    cov=acts.T@acts/len(acts)+damping*np.eye(acts.shape[1])
    nat=grad@np.linalg.inv(cov)
    U,S,Vt=np.linalg.svd(nat,full_matrices=False)
    return U[:,:rank]*np.sqrt(S[:rank]), np.sqrt(S[:rank])[:,None]*Vt[:rank]
def pro_kv(keys):
    mean=keys.mean(0,keepdims=True)
    return keys-mean, mean
def calkv_compensate(discarded_keys, discarded_values):
    return discarded_keys.mean(0), discarded_values.mean(0)
