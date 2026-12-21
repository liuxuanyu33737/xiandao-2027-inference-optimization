"""Confirm the full-forward dispatch improvement independently and package the verified winner."""
import os,sys,json,shutil,statistics,socket,hashlib,zipfile
from pathlib import Path
import numpy as np
FIRST=Path("outputs/slurm-1194814/verified").resolve()
BASE=Path("outputs/slurm-1190144/confirmed/verified/submission").resolve()
FULL=FIRST/"base_full/submission"
sys.path.insert(0,str(BASE/"training/mirror_stream"));import speed
OUT=Path("outputs")/("slurm-"+os.environ["SLURM_JOB_ID"])/"confirmed"
def main():
    OUT.mkdir(parents=True)
    report=json.loads((FIRST/"results.json").read_text())
    paths=dict(base=BASE,base_full=FULL);times={n:[] for n in paths}
    for i in range(18):
        for name in list(paths) if i%2==0 else list(paths)[::-1]:
            a,t=speed.run(paths[name],speed.PUBLIC,OUT/(name+".npy"))
            assert speed.digest(a)==report["results"][name]["sha400"]
            times[name].append(t)
    timing={n:dict(mean=statistics.mean(v),times=v,triples=[statistics.mean(v[i:i+3]) for i in range(0,18,3)]) for n,v in times.items()}
    report["dispatch_confirmation"]=dict(node=socket.gethostname(),results=timing,gain=1-timing["base_full"]["mean"]/timing["base"]["mean"])
    better=all(report["results"]["base_full"][key]>=report["results"]["base"][key] for key in ("cal","audit","dice"))
    faster=timing["base_full"]["mean"]<timing["base"]["mean"] and report["results"]["base_full"]["mean"]<report["results"]["base"]["mean"]
    report["adopted"]="base_full" if better and faster else "base"
    report["final_rule"]="Keep full dispatch when calibration, audit and overall public Dice do not decrease and process latency improves on both measured nodes. Training-only fresh/finetuned candidates failed to beat the current weights."
    if report["adopted"]=="base_full":
        sub=OUT/"package/submission";shutil.copytree(FULL,sub,ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy2(FULL.parent/"requirements.txt",sub.parent)
        material=sub/"training/teacher_upgrade_20261123";material.mkdir()
        for name in ("teacher.py","teacher_widen.py","widen.py","finalize_teacher.py","student.py","fresh_student.py","verify_fresh.py","confirm_full.py"):shutil.copy2(Path(__file__).parent/name,material/name)
        (material/"results.json").write_text(json.dumps(report,indent=2))
        (material/"README.md").write_text("Stronger teacher experiment is recorded here, including unsuccessful student training. The adopted inference change uses the original pruned/fused weights and disables the old Early Exit by setting exit_cutoff=1e20. The normal entry calls the full native forward path with the existing attention and spatial readout. model.bin and all trained model coefficients are unchanged. Measured outputs improve public validation Dice and fresh-process latency on two nodes. This gain is due to inference dispatch, not a new distilled student. Teacher checkpoint paths and measurements are in results.json. Public validation split has been reused. Rebuild with bash submission/csrc/build.sh gfx936.\n")
        archive=OUT/"full-hip-pruned-fused-full-forward.zip"
        with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED,compresslevel=9) as z:
            for p in sorted(sub.parent.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:z.write(p,p.relative_to(sub.parent))
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None;z.extractall(OUT/"checked")
        for src,tag in ((speed.PUBLIC,"400"),(speed.VAL,"320")):
            a,_=speed.run(OUT/"checked/submission",src,OUT/"checked.npy")
            assert speed.digest(a)==report["results"]["base_full"]["sha"+tag]
        for n in (1,17,103):
            x=np.random.default_rng(n).normal(size=(n,128,128)).astype("f4");x[0]=0
            src=OUT/("odd"+str(n)+".npy");np.save(src,x)
            a,_=speed.run(OUT/"checked/submission",src,OUT/"odd.npy");b,_=speed.run(FULL,src,OUT/"odd-source.npy")
            assert np.array_equal(a,b)
        report["archive"]=dict(name=archive.name,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),bytes=archive.stat().st_size)
    report["teacher_weight_artifact"]=dict(path="outputs/slurm-1194551/teacher/continue32.pt",sha256="6330a109be1d7bd41de39f8af8c05f3f9050ab0d1ca5eb69762062938abd398a",tta_all320=report["teacher"]["metrics"]["continue32"]["all320"]["dice"])
    (OUT/"results.json").write_text(json.dumps(report,indent=2))
    print("DONE",report["adopted"],{n:v["mean"] for n,v in timing.items()},flush=True)
if __name__=="__main__":main()
