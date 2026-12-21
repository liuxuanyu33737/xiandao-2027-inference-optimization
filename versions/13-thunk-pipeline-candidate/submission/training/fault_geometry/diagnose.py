import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import max_pool2d

out = Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])
out.mkdir(exist_ok=True)
mask=np.load("outputs/slurm-1185960/weight-average/full-mask.npy")
assert hashlib.sha256(mask.tobytes()).hexdigest()=="98a06d17ce3db65ff76794d0d9e0eb6b2daec429c9e3b222825f612f52059863"
pred=torch.from_numpy(mask[:160]).cuda().bool()[:,None]
lab=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[1280:1440].copy()).cuda().bool()[:,None]
def count(a): return int(a.sum())
tp, fp, fn=pred&lab,pred&~lab,lab&~pred
report=dict(tp=count(tp),fp=count(fp),fn=count(fn),empty_labels=int((lab.flatten(1).sum(1)==0).sum()),near_errors={})
for r in (1,2,4):
    near_label=max_pool2d(lab.float(),2*r+1,1,r)>0
    near_pred=max_pool2d(pred.float(),2*r+1,1,r)>0
    report["near_errors"][r]=dict(fp=count(fp&near_label)/count(fp),fn=count(fn&near_pred)/count(fn))
def dice(p,t):return 2*count(p&t)/(count(p)+count(t))
report["depth_quarters"]=[dice(pred[:,:,i:i+32],lab[:,:,i:i+32]) for i in range(0,128,32)]
report["foreground_fraction"]=count(lab)/lab.numel()
(out/"diagnose.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report))
