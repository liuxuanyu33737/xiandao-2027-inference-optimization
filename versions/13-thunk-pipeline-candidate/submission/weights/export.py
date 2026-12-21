"""Offline conversion only. Run with the original U-Net checkpoint and a .bin path."""
import sys
import numpy as np
import torch

def export(source, target):
    state = torch.load(source,map_location="cpu",weights_only=True)["model"]
    stages = ("enc1","enc2","enc3","bridge","dec3","dec2","dec1")
    layers = [f"{stage}.{index}" for stage in stages for index in (0,2)] + ["head"]
    keys = [f"{layer}.{kind}" for layer in layers for kind in ("weight","bias")]
    assert set(keys)==set(state)
    values = np.concatenate([state[key].detach().numpy().astype(np.float32).ravel() for key in keys])
    values.astype('<f4',copy=False).tofile(target)

if __name__ == "__main__":
    export(*sys.argv[1:])
