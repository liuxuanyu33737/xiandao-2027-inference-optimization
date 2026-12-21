import hashlib,json,os,shutil,socket,statistics,sys,zipfile
from pathlib import Path
import numpy as np
ROOT=Path.cwd();HERE=Path(__file__).resolve().parent
FIRST=ROOT/"outputs/slurm-1188158/exit"
FIT=ROOT/"outputs/slurm-1188142/fit"
sys.path.insert(0,str(FIRST/"full/submission/training/mirror_stream"))
import speed
out=ROOT/"outputs"/("slurm-"+os.environ["SLURM_JOB_ID"])/"confirm";out.mkdir(parents=True)
report=json.loads((FIRST/"results.json").read_text())
names=["full","10","25","50","all"]
times={n:[] for n in names}
for r in range(12):
    order=names[r%len(names):]+names[:r%len(names)]
    for n in (order if r%2==0 else order[::-1]):
        a,t=speed.run(FIRST/n/"submission",speed.PUBLIC,out/(n+"-temporary.npy"))
        assert speed.digest(a)==report["results"][n]["sha400"]
        times[n].append(t)
rows={n:dict(times=v,mean=statistics.mean(v),triples=[statistics.mean(v[i:i+3]) for i in (0,3,6,9)]) for n,v in times.items()}
report["confirmation"]=dict(node=socket.gethostname(),results=rows)
report["pooled_means"]={n:statistics.mean(times[n]+report["results"][n]["times"]) for n in names}
# Keep a speed-oriented fallback only if it gained on both machines and its
# observed validation Dice loss stays within 0.001.
baseline=report["results"]["full"]
eligible=[n for n in ("10","25","50") if baseline["dice"]-report["results"][n]["dice"]<=.001 and rows[n]["mean"]<rows["full"]["mean"] and report["results"][n]["mean"]<baseline["mean"]]
if eligible:
    n=min(eligible,key=lambda k:report["pooled_means"][k])
    dest=out/"candidate/submission";shutil.copytree(FIRST/n/"submission",dest)
    shutil.copy2(FIRST/n/"requirements.txt",dest.parent)
    extra=dest/"training/early_exit";extra.mkdir()
    for f in ("exit_fit.py","exit_bench.py","exit_ops.hip","confirm.py"):shutil.copy2(HERE/f,extra/f)
    for f in ("exit.pt","fit.json"):shutil.copy2(FIT/f,extra/f)
    (extra/"selection.json").write_text(json.dumps(dict(variant=n,threshold=report["fit"]["rows"][n]["threshold"]),indent=2))
    with (dest/"training/README.md").open("a") as f:
        f.write("\nEarly-exit candidate: run training/early_exit/exit_fit.py on one DCU with official data in data/. Only the auxiliary head and gate are fitted. The included exit.pt and selection.json define the fixed gate; csrc/exit_weights.inc and exit_config.inc contain the exported values. Rebuild using bash submission/csrc/build.sh gfx936. To export again, apply exit_bench.prepare to a clean attention baseline and then exit_bench.set_cut with the fixed threshold.\n")
    archive=out/"full-hip-early-exit.zip"
    with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
        for p in sorted(dest.parent.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:z.write(p,p.relative_to(dest.parent))
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(out/"verified")
    for src,tag in ((speed.VAL,"sha320"),(speed.PUBLIC,"sha400")):
        a,_=speed.run(out/"verified/submission",src,out/"check.npy")
        assert speed.digest(a)==report["results"][n][tag]
    report.update(archive=archive.name,archived_variant=n,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
(out/"final-results.json").write_text(json.dumps(report,indent=2))
print("DONE",report["pooled_means"],{n:rows[n]["mean"] for n in names},report.get("archive"),flush=True)
