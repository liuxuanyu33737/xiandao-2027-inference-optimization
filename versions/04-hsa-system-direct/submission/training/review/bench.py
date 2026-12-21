"""Re-evaluate current/wide/TTA/ensemble submissions with fresh-process end-to-end timings."""
import hashlib,json,os,shutil,socket,statistics,subprocess,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path("[REMOTE_WORK_ROOT]")
assert Path.cwd().resolve()==ROOT and os.environ.get("SLURM_JOB_ID")
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from native_prepare import prepare,export,main_source,FAST,LAYERS
specpath=ROOT/"experiments/tricks_20261121"
sys.path.insert(0,str(specpath))
from run import Net
OUT=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"review-native"
OUT.mkdir(parents=True,exist_ok=False)
torch.set_num_threads(4);torch.set_num_interop_threads(1)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
paths={
"w16":ROOT/"outputs/slurm-1176848/continue/bn_dilate300/best.pt",
"w24":ROOT/"outputs/slurm-1185161/tricks2/width24/best.pt",
"w32":ROOT/"outputs/slurm-1185161/tricks2/width32/best.pt"}
templates={}
for width in (16,32):
 sub=OUT/("runtime"+str(width))/"submission"
 prepare(sub,width==32)
 p=subprocess.run(["bash",str(sub/"csrc/build.sh"),"gfx936"],capture_output=True,text=True,timeout=240)
 (OUT/("build"+str(width)+".log")).write_text(p.stdout+p.stderr)
 assert p.returncode==0,p.stderr[-3000:]
 templates[width]=sub
entries={"baseline":FAST}
plans={
"w16_hflip":(["w16"],True,16),
"w24":(["w24"],False,32),"w24_hflip":(["w24"],True,32),
"w32":(["w32"],False,32),"w32_hflip":(["w32"],True,32),
"ensemble24_32":(["w24","w32"],False,32),
"ensemble24_32_hflip":(["w24","w32"],True,32)}
for name,(models,mirror,width) in plans.items():
 sub=OUT/name/"submission";shutil.copytree(templates[width],sub)
 weights=[]
 for i,model in enumerate(models):
  dest=sub/"weights"/("model"+str(i)+".bin")
  export(paths[model],dest,{"w16":16,"w24":24,"w32":32}[model])
  weights.append(dest.name)
 (sub/"main.py").write_text(main_source(weights,mirror))
 entries[name]=sub
# Formal input path matches the existing benchmarks; reference evaluation uses the same float32 input.
src=ROOT/"outputs/slurm-1144808/public400.npy"
val=ROOT/"outputs/slurm-1171973/learn570-verified/validation320.npy"
raw=np.load(val).astype(np.float64);sd=raw.std((1,2),keepdims=True);raw-=raw.mean((1,2),keepdims=True)
np.divide(raw,sd,out=raw,where=sd!=0)
x=torch.from_numpy(raw.astype(np.float32)[:,None]).cuda()
truth=np.load(ROOT/"data/label.npy",mmap_mode="r")[1280:].astype(bool)
models={}
for name,width in (("w16",16),("w24",24),("w32",32)):
 model=Net(False,2,False,width).cuda().eval()
 model.load_state_dict(torch.load(paths[name],map_location="cpu",weights_only=False)["model"])
 models[name]=model
# Verify the zero-channel padding conversion against the original width24 model.
pad=Net(False,2,False,32).cuda().eval();state=pad.state_dict()
values=np.fromfile(entries["w24"]/"weights/model0.bin",dtype="<f4");offset=0
for layer in LAYERS:
 for kind in ("weight","bias"):
  key=layer+"."+kind;n=state[key].numel()
  state[key]=torch.from_numpy(values[offset:offset+n].copy()).reshape(state[key].shape)
  offset+=n
assert offset==len(values);pad.load_state_dict(state)
with torch.inference_mode():torch.testing.assert_close(pad(x[:2]),models["w24"](x[:2]),rtol=1e-3,atol=1e-3)
del pad
def infer(sub,src,dst):
 t=time.perf_counter_ns()
 p=subprocess.run([sys.executable,"-c",'import sys;from main import main;main(sys.argv[1],sys.argv[2],"cuda:0")',str(src),str(dst)],env=dict(os.environ,PYTHONPATH=str(sub)),capture_output=True,timeout=90)
 seconds=(time.perf_counter_ns()-t)/1e9
 if p.returncode:raise RuntimeError(p.stderr.decode(errors="replace")[-2000:])
 arr=np.load(dst);assert arr.dtype==np.uint8 and arr.max()<=1
 return seconds,arr
def dice(a,b):
 tp=int((a&b).sum())
 return 2*tp/max(int(a.sum())+int(b.sum()),1)
rows={}
for name,sub in entries.items():
 _,a=infer(sub,val,OUT/(name+"-320.npy"));assert a.shape==truth.shape
 if name=="baseline":keys,mirror=["w16"],False
 else:keys,mirror,_=plans[name]
 ref=[]
 with torch.inference_mode():
  for start in range(0,len(x),32):
   bx=x[start:start+32];z=0
   for key in keys:
    z=z+models[key](bx)
    if mirror:z=z+models[key](bx.flip(-1)).flip(-1)
   ref.append((z[:,0]>0).cpu().numpy())
 ref=np.concatenate(ref)
 row=dict(times=[],all320=dice(a.astype(bool),truth),calibration=dice(a[:160].astype(bool),truth[:160]),audit=dice(a[160:].astype(bool),truth[160:]),torch_dice=dice(ref,truth),pixel_disagreement=int(np.count_nonzero(a!=ref)))
 assert abs(row["all320"]-row["torch_dice"])<.001,(name,row)
 rows[name]=row;print(name,"DICE",row["all320"],"torch",row["torch_dice"],flush=True)
names=list(entries)
for r in range(3):
 for name in names[r:]+names[:r]:
  t,a=infer(entries[name],src,OUT/(name+"-400.npy"));assert a.shape==(400,128,128)
  digest=hashlib.sha256(a.tobytes()).hexdigest()
  assert rows[name].setdefault("mask_sha256",digest)==digest
  rows[name]["times"].append(t);print(name,r,t,flush=True)
for row in rows.values():row["mean"]=statistics.mean(row["times"])
report=dict(node=socket.gethostname(),results=rows)
(OUT/"results.json").write_text(json.dumps(report,indent=2))
print("COMPLETE",json.dumps(report),flush=True)
