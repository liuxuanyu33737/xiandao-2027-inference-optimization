"""Package retained candidates and retest the extracted archives through the formal entry."""
import hashlib,importlib.util,json,os,shutil,socket,statistics,subprocess,sys,time,zipfile
from pathlib import Path
import numpy as np
ROOT=Path("[REMOTE_WORK_ROOT]")
assert Path.cwd().resolve()==ROOT and os.environ.get("SLURM_JOB_ID")
HERE=Path(__file__).resolve().parent
INITIAL=ROOT/"outputs/slurm-1185545/review-native"
WIDE=ROOT/"outputs/slurm-1185698/native-tune/w32_compact_packed_b50/submission"
NEW=ROOT/"outputs/slurm-1185714/new-native"
OUT=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"retained"
OUT.mkdir(parents=True,exist_ok=False)
def module(p,n):
 spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
wide_pack=module(ROOT/"outputs/slurm-1185698/native-tune/tools/mmac/wide_pack.py","wide_pack")
exporter=module(HERE/"native_prepare.py","native_prepare")
repro=r"""import argparse,importlib.util
from pathlib import Path
import numpy as np
import torch
from training_helpers import AdaBound,patching
p=argparse.ArgumentParser()
p.add_argument('--initial',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--method',choices=['hflip_only','dropout'],default='hflip_only')
p.add_argument('--epochs',type=int,default=60)
args=p.parse_args()
torch.set_num_threads(4);torch.set_num_interop_threads(1)
torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
path=Path(__file__).with_name('recipe.py')
spec=importlib.util.spec_from_file_location('recipe',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
m.AdaBound=AdaBound;m.patching=patching;m.INITIAL=torch.load(args.initial,map_location='cpu',weights_only=False);m.TEACHER=None
a=np.array(np.load('data/data.npy'),dtype=np.float32).astype(np.float64)
sd=a.std((1,2),keepdims=True);a-=a.mean((1,2),keepdims=True);np.divide(a,sd,out=a,where=sd!=0)
x=torch.from_numpy(a.astype(np.float32)[:,None]).cuda()
y=torch.from_numpy(np.array(np.load('data/label.npy'),dtype=np.float32)[:,None]).cuda()
args.output.mkdir(parents=True,exist_ok=False)
s=dict(m.build_specs()[0],name=args.method)
m.run_arm(s,args.output,x,y,args.epochs,20261121)
"""
candidates={
 "fast":(NEW/"hflip_only_compact_packed_b100/submission",None,NEW/"hflip_only-320.npy",NEW/"hflip_only-400.npy"),
 "balanced":(WIDE,("w32",False),INITIAL/"w32-320.npy",INITIAL/"w32-400.npy"),
 "accuracy":(WIDE,("w32",True),INITIAL/"w32_hflip-320.npy",INITIAL/"w32_hflip-400.npy"),
 "maximum":(WIDE,("ensemble24_32",True),INITIAL/"ensemble24_32_hflip-320.npy",INITIAL/"ensemble24_32_hflip-400.npy")}
paths={}
archives={}
truth=np.load(ROOT/"data/label.npy",mmap_mode="r")[1280:].astype(bool)
rows={}
for name,(source,plan,refval,reftime) in candidates.items():
 folder=OUT/name;sub=folder/"submission";shutil.copytree(source,sub,ignore=shutil.ignore_patterns("__pycache__"))
 if plan:
  key,mirror=plan
  if key=="ensemble24_32":
   for i,model in enumerate(("w24","w32")):
    src=INITIAL/key/"submission/weights"/("model"+str(i)+".bin")
    dst=sub/"weights"/src.name
    dst.write_bytes(wide_pack.repack(src.read_bytes(),(16,32,64,128)))
   models=["model0.bin","model1.bin"]
  else:models=["model0.bin"]
  (sub/"main.py").write_text(exporter.main_source(models,mirror))
 # Prune unused inherited weight binaries in this new package only.
 used={"model.bin"} if name=="fast" else set(models)
 for p in (sub/"weights").glob("*.bin"):
  if p.name not in used:p.unlink()
 (folder/"requirements.txt").write_text("")
 recipe=sub/"training/review";recipe.mkdir()
 for fname in ("native_prepare.py","models_host.inc","train_new.py","training_helpers.py","recipe.py","bench.py","tune.py","verify_new.py","finalize.py"):
  shutil.copy2(HERE/fname,recipe/fname)
 shutil.copy2(ROOT/"experiments/tricks_20261121/run.py",recipe/"tricks_training.py")
 shutil.copy2(ROOT/"outputs/slurm-1185714/new-native/tools/mmac/pack.py",recipe/"pack16.py")
 shutil.copy2(ROOT/"outputs/slurm-1185698/native-tune/tools/mmac/wide_pack.py",recipe/"pack32.py")
 (recipe/"reproduce_small.py").write_text(repro)
 for label,path in (("new_training",ROOT/"outputs/slurm-1185584/article-new"),("capacity_training",ROOT/"outputs/slurm-1185161/tricks2")):
  for f in ("protocol.json","summary.json"):
   shutil.copy2(path/f,recipe/(label+"-"+f))
 # Source for the article and DeepSeek screen is retained separately, without modifying their records.
 with (sub/"training/README.md").open("a") as f:
  f.write("\nAdditional retained experiment "+name+". Inputs are NHW float32; z-score is per image using float64 statistics. Threshold0.50. All weights use official training images0:1280 only. Validation1280:1600 was seen in prior rounds.\n")
  f.write("Small checkpoint reproduction uses the existing initial training and continuation recipes, then review/reproduce_small.py --initial <continued best.pt> --output <folder> --method hflip_only --epochs60. Wide checkpoints use review/tricks_training.py --epochs300 --arms width24,width32 --output <folder> --seed20261216. Batch size and model averaging path are fixed in packaged sources/main.\n")
  f.write("Weights must be exported offline with submission/weights/export.py (small) or review/native_prepare.py export() (wide, including exact zero-channel padding24->32). Prepack those raw float weight binaries with review/pack16.py or review/pack32.py repack(raw,(16,32,64,128)); the packaged source expects this offline half matrix layout. Rebuild with bash submission/csrc/build.sh gfx936 in the DTK25.04.2 environment. For maximum, export and pack width24 as model0.bin and width32 as model1.bin.\n")
 archive=OUT/("full-hip-tricks-"+name+".zip")
 with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED) as z:
  for p in sorted(folder.rglob("*")):
   if p.is_file() and "__pycache__" not in p.parts:z.write(p,p.relative_to(folder))
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  extract=OUT/("unpacked-"+name);z.extractall(extract)
 paths[name]=extract/"submission";archives[name]=archive
 rows[name]=dict(times=[],archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),reference320=str(refval),reference400=str(reftime))
paths["baseline"]=ROOT/"outputs/slurm-1179291/matrix/overlap3io-b100-mmaAll/submission"
rows["baseline"]=dict(times=[])
def infer(sub,src,dst):
 t=time.perf_counter_ns()
 p=subprocess.run([sys.executable,"-c",'import sys;from main import main;main(sys.argv[1],sys.argv[2],"cuda:0")',str(src),str(dst)],env=dict(os.environ,PYTHONPATH=str(sub)),capture_output=True,timeout=90)
 assert p.returncode==0,p.stderr[-3000:]
 a=np.load(dst);assert a.dtype==np.uint8 and a.max()<=1
 return (time.perf_counter_ns()-t)/1e9,a
val=ROOT/"outputs/slurm-1171973/learn570-verified/validation320.npy"
for n,sub in paths.items():
 _,a=infer(sub,val,OUT/(n+"-320.npy"));assert a.shape==truth.shape
 if n!="baseline":assert np.array_equal(a,np.load(rows[n]["reference320"])),n
 p=a.astype(bool)
 rows[n]["all320"]=2*int((p&truth).sum())/(int(p.sum())+int(truth.sum()))
 rows[n]["calibration"]=2*int((p[:160]&truth[:160]).sum())/(int(p[:160].sum())+int(truth[:160].sum()))
 rows[n]["audit"]=2*int((p[160:]&truth[160:]).sum())/(int(p[160:].sum())+int(truth[160:].sum()))
 print(n,"Dice",rows[n]["all320"],flush=True)
# Every packaged variant is tested on an unrelated3-image input including a constant image.
rng=np.random.default_rng(1489);sample=rng.normal(size=(3,128,128)).astype(np.float32);sample[1]=3.
np.save(OUT/"three.npy",sample)
for n,sub in paths.items():
 _,a=infer(sub,OUT/"three.npy",OUT/(n+"-three.npy"));assert a.shape==sample.shape
names=list(paths)
for r in range(3):
 for n in names[r:]+names[:r]:
  t,a=infer(paths[n],ROOT/"outputs/slurm-1144808/public400.npy",OUT/(n+"-400.npy"));assert a.shape==(400,128,128)
  if n!="baseline":assert np.array_equal(a,np.load(rows[n]["reference400"])),n
  digest=hashlib.sha256(a.tobytes()).hexdigest();assert rows[n].setdefault("mask_sha256",digest)==digest
  rows[n]["times"].append(t);print(n,r,t,flush=True)
for r in rows.values():r["mean"]=statistics.mean(r["times"])
report=dict(node=socket.gethostname(),results=rows,artifacts={k:str(v) for k,v in archives.items()},caveat="Compute-node full400 public input, fresh-process3-run means. Official platform timing has not been submitted. Dice is the same repeatedly observed320-image public validation.")
(OUT/"results.json").write_text(json.dumps(report,indent=2))
# Publish fresh named artifacts only after all extraction, shape, correctness and timing checks pass.
publish=ROOT/"outputs/tricks-review-20261121";publish.mkdir(exist_ok=False)
for n,archive in archives.items():shutil.copy2(archive,publish/archive.name)
shutil.copy2(OUT/"results.json",publish/"results.json")
for label,path in (("deepseek-native",INITIAL),("new-methods",NEW)):
 shutil.copy2(path/"results.json",publish/(label+".json"))
print("COMPLETE",json.dumps(report),flush=True)
