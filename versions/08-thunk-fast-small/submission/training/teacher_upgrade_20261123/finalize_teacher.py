"""Retain earlier four-model teacher ensembles when adding the widened model."""
import itertools,json,numpy as np,torch
from pathlib import Path
torch.set_num_threads(4)
root=Path("outputs/slurm-1194684/teacher");p=root/"results.json";r=json.loads(p.read_text())
z={n:torch.from_numpy(np.load(root/(n+"-logits320.npy"))) for n in r["checkpoints"]}
t=torch.from_numpy(np.load("data/label.npy",mmap_mode="r")[1280:].copy()).bool()[:,None]
def metric(a,y):
    m=a>0;tp=int((m&y).sum());fp=int((m&~y).sum());fn=int((~m&y).sum())
    return dict(dice=2*tp/(2*tp+fp+fn),precision=tp/(tp+fp),recall=tp/(tp+fn))
r["before_quad_selection"]=r["chosen"]
for members in itertools.combinations(z,4):
    name="+".join(members);weights={n:.25 for n in members};a=sum(z[n]*w for n,w in weights.items())
    r["ensembles"][name]=weights
    r["metrics"][name]=dict(cal=metric(a[:160],t[:160]),audit=metric(a[160:],t[160:]),all320=metric(a,t))
chosen=max(r["metrics"],key=lambda n:r["metrics"][n]["cal"]["dice"])
r["chosen"]=chosen;r["ensemble"]=r["ensembles"][chosen]
r["final_selection_note"]="Earlier four-model combinations retained. Equal logit blends selected on calibration only. Audit reused across previous experiments."
p.write_text(json.dumps(r,indent=2))
print("FINAL_TEACHER",chosen,r["metrics"][chosen],r["ensemble"],flush=True)
