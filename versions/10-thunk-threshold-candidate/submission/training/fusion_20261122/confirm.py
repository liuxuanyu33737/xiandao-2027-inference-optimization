"""Independently verify the selected fusion and package its complete normal entry point."""
import os,sys,json,statistics,zipfile,shutil,socket,hashlib
from pathlib import Path
import numpy as np
FIRST=Path("outputs/slurm-1190139/fusion").resolve()
record=json.loads((FIRST/"results.json").read_text())
best=record["best"]
BASE=FIRST/"base/submission"
sys.path.insert(0,str(BASE/"training/mirror_stream"))
import speed
OUT=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"confirmed"
OUT.mkdir(parents=True,exist_ok=True)
times={n:[] for n in dict.fromkeys(("base",best))}
for i in range(18):
    for n in list(times) if i%2==0 else list(times)[::-1]:
        a,t=speed.run(FIRST/n/"submission",speed.PUBLIC,OUT/(n+".npy"))
        assert speed.digest(a)==record["metrics"][n]["sha400"]
        times[n].append(t)
summary={n:dict(mean=statistics.mean(v),triples=[statistics.mean(v[i:i+3]) for i in range(0,18,3)],times=v) for n,v in times.items()}
gain=1-summary[best]["mean"]/summary["base"]["mean"]
record["confirmation"]=dict(node=socket.gethostname(),metrics=summary,gain=gain)
chosen=best if gain>0 and record["gain"]>0 else "base"
record["adopted"]=chosen
sub=OUT/"package/submission"
shutil.copytree(FIRST/chosen/"submission",sub,ignore=shutil.ignore_patterns("__pycache__"))
shutil.copy2(FIRST/chosen/"requirements.txt",sub.parent)
notes=sub/"training/fusion_20261122";notes.mkdir(exist_ok=True)
for n in ("compare.py","confirm.py"):shutil.copy2(Path(__file__).parent/n,notes/n)
(notes/"measurements.json").write_text(json.dumps(record,indent=2))
(notes/"README.md").write_text("Upsample/concat loads are fused into selected packed MMAC convolution kernels. Selection: "+chosen+". The input normalization, weights, output threshold and Early Exit gate are inherited from the 112-channel pruned submission. Scratch buffers have been relocated to preserve source lifetimes. Rebuild with bash submission/csrc/build.sh gfx936 after loading DTK. Measurement scripts use project-local benchmark inputs. See measurements.json for timing and output hashes.\n")
archive=OUT/"full-hip-pruned-fused.zip"
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
    for p in sorted(sub.parent.rglob("*")):
        if p.is_file():z.write(p,p.relative_to(sub.parent))
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    z.extractall(OUT/"verified")
for src,tag in ((speed.PUBLIC,"400"),(speed.VAL,"320")):
    a,_=speed.run(OUT/"verified/submission",src,OUT/("checked"+tag+".npy"))
    assert speed.digest(a)==record["metrics"][chosen]["sha"+tag]
record["archive"]=dict(name=archive.name,size=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
(OUT/"results.json").write_text(json.dumps(record,indent=2))
print("DONE",chosen,"first",record["gain"],"second",gain,{n:v["mean"] for n,v in summary.items()},flush=True)
