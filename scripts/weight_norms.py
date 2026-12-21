"""Weight-norm summary of exported networks (a cheap flatness/norm proxy, used only as a confound check
for the behavioral probe; it is not part of the probe).
Usage: python weight_norms.py <weights.pt> [<weights.pt> ...]
"""
import sys
import torch
for path in sys.argv[1:]:
    blob = torch.load(path, map_location="cpu", weights_only=False)
    sd = blob["model"]
    total = sum(float(v.float().pow(2).sum()) for v in sd.values() if v.dtype.is_floating_point) ** 0.5
    mlp = sum(float(v.float().pow(2).sum()) for k, v in sd.items() if "mlp" in k.lower() and v.dtype.is_floating_point) ** 0.5
    attn = sum(float(v.float().pow(2).sum()) for k, v in sd.items() if "attn" in k.lower() and v.dtype.is_floating_point) ** 0.5
    emb = sum(float(v.float().pow(2).sum()) for k, v in sd.items() if "emb" in k.lower() and v.dtype.is_floating_point) ** 0.5
    print(f"{path.split('/')[-2]+'/'+path.split('/')[-1][:48]:70s} step={blob.get('step'):>7} grok={blob.get('grok_step')} "
          f"|W|={total:8.2f} mlp={mlp:7.2f} attn={attn:7.2f} emb={emb:7.2f}")
