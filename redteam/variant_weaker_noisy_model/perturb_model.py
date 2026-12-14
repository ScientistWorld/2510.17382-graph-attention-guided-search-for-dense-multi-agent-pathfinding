#!/usr/bin/env python3
"""Make a degraded copy of the finetuned MAGAT+ TorchScript model: every weight
tensor gets Gaussian noise of `sigma` x (its own std). A stand-in for a
less-well-trained policy (the container has no torch_geometric, so the
pretrained-only checkpoint cannot be re-traced here)."""
import sys
import torch

src, dst, sigma = sys.argv[1], sys.argv[2], float(sys.argv[3])
m = torch.jit.load(src, map_location="cpu")
g = torch.Generator().manual_seed(0)
n = 0
with torch.no_grad():
    for p in m.parameters():
        if p.numel() > 1 and p.dtype.is_floating_point:
            p.add_(torch.randn(p.shape, generator=g) * sigma * p.std())
            n += 1
m.save(dst)
print(f"perturbed {n} tensors with sigma={sigma}; saved {dst}")
