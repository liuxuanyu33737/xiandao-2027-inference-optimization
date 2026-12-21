"""Native verify the nine new single-model experiments and tune the best width16 model."""
import importlib.util,json,os,re,shutil,socket,statistics,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np
ROOT=Path("[REMOTE_WORK_ROOT]")
assert Path.cwd().resolve()==ROOT and os.environ.get("SLURM_JOB_ID")
HERE=Path(__file__).resolve().parent
SOURCE=ROOT/"outputs/slurm-1185584/article-new"
OUT=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"new-native"
OUT.mkdir(parents=True,exist_ok=False)
FAST=ROOT/"outputs/slurm-1179291/matrix/overlap3io-b100-mmaAll/submission"
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
exporter=module(FAST/"weights/export.py","exporter")
summary=json.loads((SOURCE/"summary.json").read_text())
entries={"baseline":FAST}
for row in summary:
 name=row["spec"]["name"];sub=OUT/name/"submission";shutil.copytree(FAST,sub,ignore=shutil.ignore_patterns("__pycache__"))
 exporter.export(row["checkpoint"],sub/"weights/model.bin");entries[name]=sub
def infer(sub,src,dest):
 start=time.perf_counter_ns()
 p=subprocess.run([sys.executable,"-c",'import sys;from main import main;main(sys.argv[1],sys.argv[2],"cuda:0")',str(src),str(dest)],env=dict(os.environ,PYTHONPATH=str(sub)),capture_output=True,timeout=90)
 assert p.returncode==0,p.stderr[-2000:]
 arr=np.load(dest);assert arr.dtype==np.uint8 and arr.max()<=1
 return (time.perf_counter_ns()-start)/1e9,arr
def dice(a,b):return 2*int((a&b).sum())/max(int(a.sum())+int(b.sum()),1)
val=ROOT/"outputs/slurm-1171973/learn570-verified/validation320.npy"
truth=np.load(ROOT/"data/label.npy",mmap_mode="r")[1280:].astype(bool)
rows={}
for name,sub in entries.items():
 _,a=infer(sub,val,OUT/(name+"-320.npy"));assert a.shape==truth.shape
 row=dict(times=[],all320=dice(a.astype(bool),truth),calibration=dice(a[:160].astype(bool),truth[:160]),audit=dice(a[160:].astype(bool),truth[160:]))
 if name!="baseline":
  expected=next(r["all320"]["0.50"]["dice"] for r in summary if r["spec"]["name"]==name)
  assert abs(row["all320"]-expected)<.001,(name,row,expected)
 rows[name]=row;print(name,row["all320"],flush=True)
best=max(rows,key=lambda n:rows[n]["calibration"])
print("SELECTED",best,flush=True)
with zipfile.ZipFile(ROOT/"experiments/speed08/third.zip") as z:z.extractall(OUT/"tools")
arena=module(OUT/"tools/arena/prepare.py","arena")
packer=module(OUT/"tools/mmac/pack.py","packer")
for batch in (50,100,200,400):
 name=best+"_compact_packed_b"+str(batch);sub=OUT/name/"submission"
 shutil.copytree(entries[best],sub)
 arena.prepare(sub)
 p=sub/"csrc/unet_np.hip";s=p.read_text()
 s,count=re.subn(r"constexpr int kMaxBatch = \d+;",f"constexpr int kMaxBatch = {batch};",s);assert count==1
 inc='#include "conv_mmac.hip"';s=s.replace(inc,'#define SPEED08_MMAC_PACKED\n'+inc);p.write_text(s)
 shutil.copy2(OUT/"tools/mmac/conv_mmac.hip",sub/"csrc/conv_mmac.hip")
 w=sub/"weights/model.bin";w.write_bytes(packer.repack(w.read_bytes(),(16,32,64,128)))
 proc=subprocess.run(["bash",str(sub/"csrc/build.sh"),"gfx936"],capture_output=True,text=True,timeout=240)
 (OUT/(name+"-build.log")).write_text(proc.stdout+proc.stderr)
 assert proc.returncode==0,proc.stderr[-3000:]
 _,a=infer(sub,val,OUT/(name+"-320.npy"))
 assert np.array_equal(a,np.load(OUT/(best+"-320.npy"))),name
 entries[name]=sub;rows[name]={**rows[best],"times":[]}
# Native horizontal flip candidate for the selected trained model.
name=best+"_hflip";sub=OUT/name/"submission"
shutil.copytree(ROOT/"outputs/slurm-1185545/review-native/w16_hflip/submission",sub,ignore=shutil.ignore_patterns("__pycache__"))
exporter.export(SOURCE/best/"best.pt",sub/"weights/model0.bin")
entries[name]=sub
_,a=infer(sub,val,OUT/(name+"-320.npy"))
rows[name]=dict(times=[],all320=dice(a.astype(bool),truth),calibration=dice(a[:160].astype(bool),truth[:160]),audit=dice(a[160:].astype(bool),truth[160:]))
expected=next(r["all320_tta"]["0.50"]["dice"] for r in summary if r["spec"]["name"]==best)
assert abs(rows[name]["all320"]-expected)<.001
# Time baseline, successful new methods, and the four exact-output speed variants.
names=["baseline",best,"dropout",name]+[n for n in entries if "_compact_" in n]
names=list(dict.fromkeys(names))
for r in range(3):
 for n in names[r:]+names[:r]:
  t,a=infer(entries[n],ROOT/"outputs/slurm-1144808/public400.npy",OUT/(n+"-400.npy"));assert a.shape==(400,128,128)
  rows[n]["times"].append(t);print(n,r,t,flush=True)
for n in names:rows[n]["mean"]=statistics.mean(rows[n]["times"])
chosen=min((n for n in names if n==best or n.startswith(best+"_compact")),key=lambda n:rows[n]["mean"])
report=dict(node=socket.gethostname(),results=rows,selected_on_calibration=best,speed_choice=chosen)
(OUT/"results.json").write_text(json.dumps(report,indent=2))
print("COMPLETE",json.dumps(report),flush=True)
