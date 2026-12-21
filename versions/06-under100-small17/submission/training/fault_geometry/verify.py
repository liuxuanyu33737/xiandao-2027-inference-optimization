"""Native validation, paired fresh-process benchmarks and archive round trips."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
import zipfile

import numpy as np
import torch
from light import Light

root=Path.cwd()
here=Path(__file__).resolve().parent
out=root/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"native"
out.mkdir(parents=True)
old=root/"outputs/slurm-1185960/weight-average/verify/submission"
geometry=root/"outputs/slurm-1186019/geometry"
light_checkpoint=root/"outputs/slurm-1186043/light/best.pt"
rawdir=root/"outputs/slurm-1185714/new-native"
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
packer=load_module("pack16",old/"training/review/pack16.py")
layers=[f"{s}.{i}" for s in ("enc1","enc2","enc3","bridge","dec3","dec2","dec1") for i in (0,2)]+["head"]
def flatten(state):
    return np.concatenate([state[n+"."+f].numpy().ravel() for n in layers for f in ("weight","bias")]).astype("<f4")
def offset(t):return math.log(t/(1-t))
base=(.75*np.fromfile(rawdir/"hflip_only/submission/weights/model.bin","<f4").astype("f8")+.25*np.fromfile(rawdir/"dropout/submission/weights/model.bin","<f4").astype("f8")).astype("<f4")
base[-1]-=offset(.6)
def pack(arr):
    return packer.repack(arr.astype("<f4").tobytes(),(16,32,64,128))
assert pack(base)==(old/"weights/model.bin").read_bytes()
def clone(name):
    sub=out/name/"submission"
    shutil.copytree(old,sub,ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy2(old.parent/"requirements.txt",sub.parent/"requirements.txt")
    return sub
def build(sub,profile=False):
    p=sub/"csrc/build.sh"
    if profile:p.write_text(p.read_text().replace("-std=c++17","-DPRA_PROFILE -std=c++17"))
    subprocess.run(["bash",str(p),"gfx936"],check=True,capture_output=True,timeout=240)
subs={"current":old}
for name in ("control","grid","geometry"):
    state=torch.load(geometry/name/"best.pt",weights_only=True)
    arr=flatten(state["model"])
    arr[-1]-=offset(state["threshold"])
    for key,weights in [(name,arr)]+([(name+"_blend",.5*base+.5*arr)] if name!="control" else []):
        sub=clone(key)
        (sub/"weights/model.bin").write_bytes(pack(weights))
        subs[key]=sub
sub=clone("light")
state=torch.load(light_checkpoint,weights_only=True)
s=state["model"]
template=torch.load(geometry/"control/best.pt",weights_only=True)["model"]
for k,v in template.items():
    if "trunk."+k in s:template[k]=s["trunk."+k]
    else:template[k]=torch.zeros_like(v)
packed=bytearray(pack(flatten(template)))
wc=sum(template[n+"."+f].numel() for n in layers[:12] for f in ("weight","bias"))
v=torch.cat([s["low.weight"].flatten(),s["high"].flatten()]).numpy().astype("<f4").tobytes()
packed[4*wc:4*wc+len(v)]=v
bias=s["low.bias"].numpy().copy()-offset(state["threshold"])
bi=4*(wc+template["dec1.0.weight"].numel())
packed[bi:bi+16]=bias.astype("<f4").tobytes()
(sub/"weights/model.bin").write_bytes(packed)
p=sub/"csrc/unet_np.hip"
source=p.read_text()
a=source.index('extern "C" int unet_forward(')
b=source.index('extern "C" int unet_forward_uint8',a)
source=source[:a]+'#include "phase_head.hip"\n'+source[b:]
a=source.index('    if ((st = upsample_concat(c6, c1')
b=source.index('    if (hipGetLastError()',a)
source=source[:a]+'''    hipLaunchKernelGGL(phase_head,dim3(blocks_for(sizes[17])),dim3(256),0,0,
                       c6,c1,p->w[12],p->b[12],p->mask,
                       static_cast<int64_t>(sizes[17]),threshold_logit);
'''+source[b:]
p.write_text(source)
shutil.copy2(here/"phase_head.hip",p.parent)
build(sub)
subs["light"]=sub
val=root/"outputs/slurm-1171973/learn570-verified/validation320.npy"
source400=root/"outputs/slurm-1144808/public400.npy"
truth=np.load("data/label.npy",mmap_mode="r")
def predict(sub,src,dst):
    start=time.perf_counter()
    p=subprocess.run([sys.executable,"-c",'import sys;from main import main;main(sys.argv[1],sys.argv[2],"cuda:0")',str(src),str(dst)],env=dict(os.environ,PYTHONPATH=str(sub)),capture_output=True,timeout=90)
    elapsed=time.perf_counter()-start
    assert p.returncode==0,p.stderr[-1500:]
    a=np.load(dst)
    assert a.dtype==np.uint8 and a.max()<=1
    return a,elapsed,p.stderr.decode()
def counts(p,t):
    t=np.asarray(t,dtype=bool)
    assert p.shape==t.shape
    tp=int((p&t).sum())
    return 2*tp/max(1,int(p.sum())+int(t.sum()))
# Lock selection before evaluating audit values.
np.save(out/"cal.npy",np.load(val,mmap_mode="r")[:160])
cal={n:counts(predict(s,out/"cal.npy",out/"cal-mask.npy")[0],truth[1280:1440]) for n,s in subs.items()}
best=max((n for n in subs if n!="light"),key=cal.get)
results={}
for n,sub in subs.items():
    a,_,_=predict(sub,val,out/(n+".npy"))
    results[n]=dict(cal=counts(a[:160],truth[1280:1440]),audit=counts(a[160:],truth[1440:]),dice=counts(a,truth[1280:]),mask_hash=hashlib.sha256(a.tobytes()).hexdigest())
assert abs(results["current"]["dice"]-.66413483926)<1e-8
model=Light(False).cuda().eval()
model.load_state_dict(state["model"])
raw=np.load(val).astype("f8")
raw-=raw.mean((1,2),keepdims=True)
sd=raw.std((1,2),keepdims=True)
np.divide(raw,sd,out=raw,where=sd!=0)
with torch.no_grad():
    a=torch.cat([model(b.cuda()) for b in torch.from_numpy(raw.astype("f4")[:,None]).split(32)])[:,0].cpu().numpy()>offset(state["threshold"])
native=np.load(out/"light.npy")
diff=float(np.mean(a!=native))
assert diff<.001 and abs(counts(a,truth[1280:])-results["light"]["dice"])<.002,(diff,results["light"])
# Report the same native model on training examples as context for public-board Dice.
train_input=out/"train-input.npy"
np.save(train_input,np.load("data/data.npy",mmap_mode="r")[:1280].astype("f4"))
tr,_,_=predict(old,train_input,out/"train-mask.npy")
training_dice=counts(tr,truth[:1280])
# Compare actual deployed entries on the same node.
names=list(dict.fromkeys(["current",best,"grid","light"]))
for n in names:results[n]["times"]=[]
for r in range(3):
    for n in names[r%len(names):]+names[:r%len(names)]:
        a,t,_=predict(subs[n],source400,out/(n+"-400.npy"))
        assert a.shape==(400,128,128)
        sha=hashlib.sha256(a.tobytes()).hexdigest()
        assert results[n].setdefault("400_sha256",sha)==sha
        results[n]["times"].append(t)
for n in names:results[n]["mean"]=statistics.mean(results[n]["times"])
profile=clone("profile")
build(profile,True)
logs=[]
for r in range(3):
    a,t,log=predict(profile,source400,out/"profile.npy")
    assert np.array_equal(a,np.load(out/"current-400.npy"))
    logs.append(log)
(out/"diagnostic-timings.txt").write_text("\n".join(logs))
probe=subprocess.run([sys.executable,"experiments/speed08v2/phase_probe.py","--submission",str(old),"--input",str(source400),"--outdir",str(out),"--controls"],capture_output=True,text=True,check=True)
(out/"phase-probe.txt").write_text(probe.stdout)
phases=[json.loads(line) for line in probe.stdout.splitlines() if '"mean_ms"' in line]
artifacts=[]
for n in names:
    if n=="current":continue
    if n!="light" and (n!=best or results[n]["audit"]<=results["current"]["audit"]):continue
    if n=="light" and results[n]["mean"]>=results["current"]["mean"]:continue
    sub=subs[n]
    dest=sub/"training/fault_geometry"
    dest.mkdir()
    for f in ("train.py","light.py","verify.py","diagnose.py","phase_head.hip"):shutil.copy2(here/f,dest/f)
    shutil.copy2(here.parent/"tricks_review_20261121/recipe.py",dest/"recipe.py")
    (dest/"selection.json").write_text(json.dumps(dict(variant=n,calibration=cal,light_threshold=state["threshold"],light_epoch=state["epoch"])))
    with (sub/"training/README.md").open("a") as f:
        f.write("\nFinal variant "+n+". See fault_geometry/train.py and light.py for the training options, verify.py for the precise export and build. Training set 0:1280, calibration 1280:1440. Keep recipe.py on PYTHONPATH.\n")
    archive=out/("full-hip-"+n+".zip")
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for f in sorted(sub.parent.rglob("*")):
            if f.is_file() and "__pycache__" not in f.parts:z.write(f,f.relative_to(sub.parent))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(out/("extracted-"+n))
    a,_,_=predict(out/("extracted-"+n)/"submission",source400,out/"archive-check.npy")
    assert hashlib.sha256(a.tobytes()).hexdigest()==results[n]["400_sha256"]
    artifacts.append(archive.name)
report=dict(node=socket.gethostname(),results=results,selected_calibration=best,training_dice_current=training_dice,light_native_vs_torch_pixel_fraction=diff,phases=phases,artifacts=artifacts)
(out/"results.json").write_text(json.dumps(report,indent=2))
print("DONE",json.dumps(report),flush=True)
