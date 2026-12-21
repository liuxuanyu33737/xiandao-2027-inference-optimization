"""Tune safe arena reuse, offline matrix weight layout and batch sizes for wide models."""
import importlib.util,json,os,re,shutil,socket,statistics,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np
ROOT=Path("[REMOTE_WORK_ROOT]")
assert Path.cwd().resolve()==ROOT and os.environ.get("SLURM_JOB_ID")
HERE=Path(__file__).resolve().parent
SOURCE=ROOT/"outputs/slurm-1185545/review-native"
OUT=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"native-tune"
OUT.mkdir(parents=True,exist_ok=False)
with zipfile.ZipFile(ROOT/"experiments/speed08/third.zip") as z:z.extractall(OUT/"tools")
def module(path,name):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
arena_source=(OUT/"tools/arena/prepare.py").read_text().replace("128, 128, 16)","128, 128, 32)")
(OUT/"tools/arena/wide.py").write_text(arena_source)
arena=module(OUT/"tools/arena/wide.py","wide_arena")
arena.PLANES=tuple(v if i in (0,17) else v*2 for i,v in enumerate(arena.PLANES))
pack_source=(OUT/"tools/mmac/pack.py").read_text()
for key in ("channels_in","channels_out"):
 pat=key+r" = \(([^)]+)\)"
 m=re.search(pat,pack_source);assert m
 vals=[int(v.strip()) for v in m[1].split(",")]
 vals=[v if v==1 else v*2 for v in vals]
 pack_source=pack_source[:m.start(1)]+", ".join(map(str,vals))+pack_source[m.end(1):]
(OUT/"tools/mmac/wide_pack.py").write_text(pack_source)
packer=module(OUT/"tools/mmac/wide_pack.py","wide_pack")
entries={"w32_reference":SOURCE/"w32/submission"}
for batch in (50,100,200,400):
 name="w32_compact_packed_b"+str(batch);sub=OUT/name/"submission"
 shutil.copytree(SOURCE/"w32/submission",sub,ignore=shutil.ignore_patterns("__pycache__"))
 arena.prepare(sub)
 p=sub/"csrc/unet_np.hip";s=p.read_text()
 s,count=re.subn(r"constexpr int kMaxBatch = \d+;",f"constexpr int kMaxBatch = {batch};",s);assert count==1
 inc='#include "conv_mmac.hip"';assert s.count(inc)==1
 s=s.replace(inc,'#define SPEED08_MMAC_PACKED\n'+inc);p.write_text(s)
 shutil.copy2(OUT/"tools/mmac/conv_mmac.hip",sub/"csrc/conv_mmac.hip")
 for w in (sub/"weights").glob("model[0-9]*.bin"):
  w.write_bytes(packer.repack(w.read_bytes(),(16,32,64,128)))
 proc=subprocess.run(["bash",str(sub/"csrc/build.sh"),"gfx936"],capture_output=True,text=True,timeout=240)
 (OUT/(name+"-build.log")).write_text(proc.stdout+proc.stderr)
 assert proc.returncode==0,proc.stderr[-3000:]
 entries[name]=sub;print(name,"built",flush=True)
def infer(sub,source,dest):
 env=dict(os.environ,PYTHONPATH=str(sub));start=time.perf_counter_ns()
 p=subprocess.run([sys.executable,"-c",'import sys;from main import main;main(sys.argv[1],sys.argv[2],"cuda:0")',str(source),str(dest)],capture_output=True,env=env,timeout=90)
 assert p.returncode==0,p.stderr[-2000:]
 return (time.perf_counter_ns()-start)/1e9,np.load(dest)
val=ROOT/"outputs/slurm-1171973/learn570-verified/validation320.npy"
reference=np.load(SOURCE/"w32-320.npy")
rows={}
for n,s in entries.items():
 _,a=infer(s,val,OUT/(n+"-320.npy"));assert np.array_equal(a,reference),n
 rows[n]=dict(times=[],different320=0)
names=list(entries)
for r in range(3):
 for n in names[r:]+names[:r]:
  t,a=infer(entries[n],ROOT/"outputs/slurm-1144808/public400.npy",OUT/(n+"-400.npy"))
  assert np.array_equal(a,np.load(SOURCE/"w32-400.npy")),n
  rows[n]["times"].append(t);print(n,r,t,flush=True)
for v in rows.values():v["mean"]=statistics.mean(v["times"])
best=min(names,key=lambda n:rows[n]["mean"])
(OUT/"results.json").write_text(json.dumps(dict(node=socket.gethostname(),results=rows,best=best),indent=2))
print("COMPLETE",best,json.dumps(rows),flush=True)
