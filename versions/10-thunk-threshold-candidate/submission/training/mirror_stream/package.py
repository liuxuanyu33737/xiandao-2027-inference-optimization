"""Select weights by calibration, verify the real entry, and package."""
import json
import math
import os
from pathlib import Path
import shutil
import sys
import zipfile

import numpy as np
import torch
import mirror
import speed

HERE=Path(__file__).resolve().parent
ROOT=Path.cwd()
OUT=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"package"
OUT.mkdir(parents=True)
TRAIN=ROOT/"outputs/slurm-1186239/mirror"
SCREEN=ROOT/"outputs/slurm-1186259/speed"
RUNTIME=json.loads((SCREEN/"results.json").read_text())["selected"]
with zipfile.ZipFile(speed.PREVIOUS) as z:z.extractall(OUT/"reference")
OLD=OUT/"reference/submission"
import importlib.util
spec=importlib.util.spec_from_file_location("packer",OLD/"training/review/pack16.py")
packer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(packer)
def packed(model,t):
    raw=np.concatenate([model[k].numpy().ravel() for k in mirror.KEYS]).astype("<f4")
    raw[-1]-=math.log(t/(1-t))
    return packer.repack(raw.tobytes(),(16,32,64,128))
assert packed(mirror.initial(),.5)==(OLD/"weights/model.bin").read_bytes()
labels=np.load("data/label.npy",mmap_mode="r")[1280:].astype(bool)
def dice(a,b):
    assert a.shape==b.shape
    return 2*int((a&b).sum())/int(a.sum()+b.sum())
def score(sub,source,truth):
    a,_=speed.run(sub,source,OUT/"prediction.npy")
    return dice(a,truth)
calfile=OUT/"cal.npy"
np.save(calfile,np.load(speed.VAL,mmap_mode="r")[:160])
scores={}
paths={}
states={}
for n in ("original","paired_control","mirror_teacher"):
    path=OUT/n/"submission"
    shutil.copytree(SCREEN/RUNTIME/"submission",path)
    shutil.copy2(OLD.parent/"requirements.txt",path.parent)
    paths[n]=path
    if n!="original":
        state=torch.load(TRAIN/(n+".pt"),map_location="cpu",weights_only=True)
        (path/"weights/model.bin").write_bytes(packed(state["model"],state["threshold"]))
        states[n]={k:v for k,v in state.items() if k!="model"}
    scores[n]=score(path,calfile,labels[:160])
best=max(scores,key=scores.get)
rows={}
for n,sub in paths.items():
    mask,_=speed.run(sub,speed.VAL,OUT/(n+".npy"))
    rows[n]=dict(calibration=scores[n],audit=dice(mask[160:],labels[160:]),all320=dice(mask,labels),val_hash=speed.digest(mask))
assert abs(rows["original"]["all320"]-.6657878300141735)<1e-8
passed=rows[best]["audit"]>rows["original"]["audit"] and rows[best]["all320"]>rows["original"]["all320"]
chosen=best if passed else "original"
sub=paths[chosen]
# Check the numerical path with new weights, separately from the training effect.
ref=OUT/"weight-reference/submission"
shutil.copytree(OLD,ref)
shutil.copy2(sub/"weights/model.bin",ref/"weights/model.bin")
tiny=np.random.default_rng(126).normal(size=(101,128,128)).astype("f4")
tiny[0]=1
np.save(OUT/"odd.npy",tiny)
hashes={}
for n,src in (("odd",OUT/"odd.npy"),("validation",speed.VAL),("public",speed.PUBLIC)):
    a,_=speed.run(sub,src,OUT/"check.npy")
    b,_=speed.run(ref,src,OUT/"reference.npy")
    assert np.array_equal(a,b),n
    hashes[n]=speed.digest(a)
extra=sub/"training/mirror_stream"
extra.mkdir()
for n in ("mirror.py","speed.py","package.py","stream.inc","fast_edges.hip"):
    shutil.copy2(HERE/n,extra/n)
shutil.copy2(HERE.parent/"tricks_review_20261121/recipe.py",extra/"recipe.py")
metadata=dict(selected_weights=chosen,selected_runtime=RUNTIME,eligible_by_calibration=best,audit_pass=passed,
    results=rows,selected_checkpoints=states,hashes=hashes,train_images=[0,1280],calibration_images=[1280,1440],audit_images=[1440,1600])
(extra/"selection.json").write_text(json.dumps(metadata,indent=2))
if chosen!="original":
    # Exact training inputs for reproducibility are kept off the timed inference path.
    torch.save(mirror.initial(),extra/"initial-folded.pt")
    for w in (24,32):
        path=ROOT/f"outputs/slurm-1185161/tricks2/width{w}/best.pt"
        torch.save(torch.load(path,map_location="cpu",weights_only=False)["model"],extra/f"teacher-{w}.pt")
    train=(extra/"mirror.py").read_text()
    train=train.replace("    rawdir=Path(", '    if (HERE/"initial-folded.pt").exists():\n        return torch.load(HERE/"initial-folded.pt",weights_only=True)\n    rawdir=Path(')
    start=train.index('            m.load_state_dict(torch.load(f"outputs/')
    end=train.index('\n',start)
    train=train[:start]+'            m.load_state_dict(torch.load(HERE/f"teacher-{w}.pt",map_location="cpu",weights_only=True))'+train[end:]
    (extra/"mirror.py").write_text(train)
    (extra/"export_model.py").write_text('''import math,sys
from pathlib import Path
import numpy as np
import torch
from mirror import KEYS
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"review"))
from pack16 import repack
state=torch.load(sys.argv[1],map_location="cpu",weights_only=True)
raw=np.concatenate([state["model"][k].numpy().ravel() for k in KEYS]).astype("<f4")
t=state["threshold"]
raw[-1]-=math.log(t/(1-t))
Path(sys.argv[2]).write_bytes(repack(raw.tobytes(),(16,32,64,128)))
''')
    # Reproduce export directly from the selected checkpoint.
    import subprocess
    subprocess.run([sys.executable,str(extra/"export_model.py"),str(TRAIN/(chosen+".pt")),str(OUT/"export-check.bin")],check=True)
    assert (OUT/"export-check.bin").read_bytes()==(sub/"weights/model.bin").read_bytes()
with (sub/"training/README.md").open("a") as f:
    f.write("\nCurrent mirror/stream experiment. The selected runtime and weights are in mirror_stream/selection.json. ")
    f.write("To rebuild the libraries, run bash submission/csrc/build.sh gfx936 under the published DTK environment. ")
    if chosen!="original":f.write("For single-DCU training run submission/training/mirror_stream/mirror.py using the official data/ from the working directory. The folded starting point and both locally trained teachers are included. Convert the selected checkpoint with export_model.py CHECKPOINT submission/weights/model.bin.")
    f.write("\n")
archive=OUT/"full-hip-mirror-fast.zip"
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    for f in sorted(sub.parent.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:z.write(f,f.relative_to(sub.parent))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    z.extractall(OUT/"checked")
mask,_=speed.run(OUT/"checked/submission",speed.PUBLIC,OUT/"archive-test.npy")
assert speed.digest(mask)==hashes["public"]
(OUT/"results.json").write_text(json.dumps(metadata,indent=2))
print("DONE",json.dumps(metadata),flush=True)
