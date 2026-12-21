"""Exploratory follow-up on the 3x3 readout, selected after inspecting both halves."""
import hashlib,json,os
from pathlib import Path
import shutil,socket,statistics,subprocess,sys,zipfile
import numpy as np
import torch
import mirror
import speed

root=Path.cwd()
here=Path(__file__).resolve().parent
out=root/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"neighbor"
out.mkdir(parents=True)
study=root/"outputs/slurm-1186345/pixel"
paths={"previous":study/"original/submission","direct":study/"neighbor/submission"}
for n in ("band","tile"):
    sub=out/n/"submission"
    shutil.copytree(paths["direct"],sub)
    shutil.copy2(paths["direct"].parent/"requirements.txt",sub.parent)
    cpp=sub/"csrc"
    p=cpp/"fast_edges.hip"
    if n=="band":
        s=p.read_text()
        marker="        const int x=pos%128,y=pos/128;"
        assert s.count(marker)==1
        p.write_text(s.replace(marker,"        if (fabsf(z-threshold)>3.f){out[i]=z>threshold;continue;}\n"+marker))
    else:
        shutil.copy2(here/"neighbor_tiled.hip",cpp)
        s=p.read_text()
        assert s.rstrip().endswith("}")
        p.write_text(s.rstrip()[:-1]+'\n#include "neighbor_tiled.hip"\n}\n')
        p=cpp/"unet_np.hip"
        s=p.read_text()
        start=s.index("    hipLaunchKernelGGL(fast_edges::head")
        end=s.index(";",start)+1
        p.write_text(s[:start]+"""    hipLaunchKernelGGL(fast_edges::tile_head,dim3(64,static_cast<unsigned>(n)),dim3(256),0,0,
                       c7,p->w[14],p->b[14],p->mask,threshold_logit);"""+s[end:])
    proc=subprocess.run(["bash",str(cpp/"build.sh"),"gfx936"],capture_output=True,text=True)
    assert proc.returncode==0,proc.stderr[-2000:]
    paths[n]=sub
# Preserve the originally measured previous submission as timing control.
with zipfile.ZipFile(speed.PREVIOUS) as z:z.extractall(out/"previous")
paths["previous"]=out/"previous/submission"
labels=np.load("data/label.npy",mmap_mode="r")[1280:].astype(bool)
def dice(a,b):return 2*int((a&b).sum())/int(a.sum()+b.sum())
rows={}
for n,sub in paths.items():
    a,_=speed.run(sub,speed.VAL,out/(n+"-val.npy"))
    rows[n]=dict(cal=dice(a[:160],labels[:160]),audit=dice(a[160:],labels[160:]),dice=dice(a,labels),val_hash=speed.digest(a),times=[])
    if n=="tile":
        assert rows[n]["val_hash"]==rows["direct"]["val_hash"]
names=list(paths)
for r in range(9):
    pos=r%len(names)
    order=names[pos:]+names[:pos]
    for n in (order if r%2==0 else order[::-1]):
        a,t=speed.run(paths[n],speed.PUBLIC,out/f"{n}-{r}.npy")
        assert rows[n].setdefault("public_hash",speed.digest(a))==speed.digest(a)
        rows[n]["times"].append(t)
assert rows["tile"]["public_hash"]==rows["direct"]["public_hash"]
for row in rows.values():row["mean"]=statistics.mean(row["times"])
eligible=[n for n in names if n!="previous" and rows[n]["val_hash"]==rows["direct"]["val_hash"] and rows[n]["public_hash"]==rows["direct"]["public_hash"]]
best=min(eligible,key=lambda n:rows[n]["mean"])
# Always create a separately named experimental package. Speed is confirmed on new nodes.
package=out/"candidate"
shutil.copytree(paths[best].parent,package,ignore=shutil.ignore_patterns("__pycache__"))
sub=package/"submission"
extra=sub/"training/mirror_stream"
for f in ("readout.py","heads_native.py","neighbor.py","neighbor_tiled.hip"):shutil.copy2(here/f,extra/f)
shutil.copy2(root/"outputs/slurm-1186306/readout/neighbor.pt",extra/"readout.pt")
torch.save(mirror.initial(),extra/"initial-folded.pt")
p=extra/"mirror.py"
s=p.read_text().replace("    rawdir=Path(", '    if (HERE/"initial-folded.pt").exists():\n        return torch.load(HERE/"initial-folded.pt",weights_only=True)\n    rawdir=Path(')
p.write_text(s)
metadata=dict(chosen=best,node=socket.gethostname(),results=rows,exploratory=True)
(extra/"neighbor-results.json").write_text(json.dumps(metadata,indent=2))
with (sub/"training/README.md").open("a") as f:
    f.write("\nFinal variant uses an additional learned 3x3 linear classifier on the 16 final feature channels; see mirror_stream/readout.py, readout.pt, heads_native.py, and neighbor.py. The network trunk was frozen. Only official images 0:1280 were used to fit the readout. Training uses the supplied initial-folded.pt and recipe.py. Build with the packaged csrc/build.sh for gfx936. The 3x3 option was pursued after looking at the existing validation split.\n")
archive=out/"full-hip-neighbor-fast.zip"
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    for f in sorted(package.rglob("*")):
        if f.is_file() and "__pycache__" not in f.parts:z.write(f,f.relative_to(package))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    z.extractall(out/"checked")
tiny=np.random.default_rng(781).normal(size=(101,128,128)).astype("f4")
tiny[0]=0
np.save(out/"odd.npy",tiny)
for tag,src in (("val",speed.VAL),("public",speed.PUBLIC),("odd",out/"odd.npy")):
    a,_=speed.run(out/"checked/submission",src,out/"check.npy")
    b,_=speed.run(paths["direct"],src,out/"ref.npy")
    assert np.array_equal(a,b),tag
(out/"results.json").write_text(json.dumps(metadata,indent=2))
print("DONE",json.dumps(metadata),flush=True)
