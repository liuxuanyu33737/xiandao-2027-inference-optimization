import sys
from pathlib import Path
import torch
from prune_native import pack
ck=torch.load(sys.argv[1],weights_only=True,map_location="cpu")
Path(sys.argv[2]).write_bytes(pack(ck["model"])[0])
