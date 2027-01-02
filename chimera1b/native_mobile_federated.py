"""Zero-Python native inference (C/Rust+Vulkan/WebGPU) export spec,
forward-only phone plasticity, binary dataset shards, federated sync.
Additive: desktop PyTorch training unchanged."""
import struct, numpy as np, hashlib, json
def export_native_spec(weights, path):
    manifest={"format":"stanbeyond-native-v1","backend":["vulkan","webgpu","cpu"],
              "tensors":{k:list(v.shape) for k,v in weights.items()}}
    with open(path,"wb") as f:
        f.write(json.dumps(manifest).encode()+b"\n")
        for k in sorted(weights): f.write(weights[k].astype(np.float16).tobytes())
    return manifest
def forward_only_plasticity(weights, acts, reward, lr=1e-4):
    # Hebbian, no backprop
    return {k:v+lr*reward*np.outer(acts,acts)[:v.shape[0],:v.shape[1]]
            if v.ndim==2 else v for k,v in weights.items()}
def write_binary_shard(rows, path):
    with open(path,"wb") as f:
        for r in rows:
            b=r.encode(); f.write(struct.pack("<I",len(b))+b)
def read_binary_shard(path):
    rows=[]; data=open(path,"rb").read(); i=0
    while i<len(data):
        n=struct.unpack("<I",data[i:i+4])[0]; i+=4
        rows.append(data[i:i+n].decode()); i+=n
    return rows
def federated_merge(base, updates):
    # single canonical weights: average all training updates on top
    out={k:v.copy() for k,v in base.items()}
    for upd in updates:
        for k in out: out[k]+=upd[k]/max(1,len(updates))
    return out
def weights_hash(weights):
    h=hashlib.sha256()
    for k in sorted(weights): h.update(weights[k].tobytes())
    return h.hexdigest()
