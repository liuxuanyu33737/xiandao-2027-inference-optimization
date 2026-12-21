"""Offline folded-weight averaging, calibration and paired native evaluation."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import time
import zipfile

import numpy as np

ROOT = Path("[REMOTE_WORK_ROOT]")
assert Path.cwd().resolve() == ROOT and os.environ.get("SLURM_JOB_ID")
OUT = ROOT / "outputs" / ("slurm-" + os.environ["SLURM_JOB_ID"]) / "weight-average"
OUT.mkdir(parents=True, exist_ok=False)
ARCHIVE = ROOT / "outputs/tricks-review-20261121/full-hip-tricks-fast.zip"
RAW = ROOT / "outputs/slurm-1185714/new-native"
with zipfile.ZipFile(ARCHIVE) as archive:
    archive.extractall(OUT / "old")
OLD = OUT / "old/submission"
shutil.copytree(OUT / "old", OUT / "candidate")
SUB = OUT / "candidate/submission"
target = SUB / "weights/model.bin"
spec = importlib.util.spec_from_file_location("pack16", SUB / "training/review/pack16.py")
packer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packer)
base = "hflip_only"
weights = {}
def raw(name):
    if name not in weights:
        path = RAW / name / "submission/weights/model.bin"
        weights[name] = np.fromfile(path, dtype="<f4")
    return weights[name]

def materialize(recipe, threshold):
    weights_sum = sum(v * raw(k).astype(np.float64) for k, v in recipe.items())
    assert abs(sum(recipe.values()) - 1) < 1e-8
    model = weights_sum.astype("<f4")
    model[-1] -= math.log(threshold / (1 - threshold))
    target.write_bytes(packer.repack(model.tobytes(), (16,32,64,128)))

def predict(sub, source, destination):
    start = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-c", 'import sys;from main import main;main(sys.argv[1],sys.argv[2],"cuda:0")', str(source), str(destination)],
        env=dict(os.environ, PYTHONPATH=str(sub)), capture_output=True, timeout=90)
    elapsed = time.perf_counter() - start
    assert proc.returncode == 0, proc.stderr[-2000:]
    mask = np.load(destination)
    assert mask.dtype == np.uint8 and mask.max() <= 1
    return mask, elapsed

def dice(mask, truth):
    assert mask.shape == truth.shape
    return 2*int((mask & truth).sum()) / max(1,int(mask.sum()) + int(truth.sum()))

val = ROOT / "outputs/slurm-1171973/learn570-verified/validation320.npy"
labels = np.load(ROOT / "data/label.npy", mmap_mode="r")[1280:].astype(bool)
cal = OUT / "cal.npy"
np.save(cal, np.load(val, mmap_mode="r")[:160])
recipes = {"original": {base:1}, "flip_dropout":{base:.75,"dropout":.25},
           "flip_teacher":{base:.75,"distillation":.25},
           "flip_regularized":{base:.5,"dropout":.25,"distillation":.25},
           "flip_diverse":{base:.6,"random_erasing":.1,"dropout":.1,"adabound":.1,"distillation":.1}}
materialize(recipes["original"], .5)
assert target.read_bytes() == (OLD/"weights/model.bin").read_bytes()
def score(recipe, threshold):
    materialize(recipe, threshold)
    mask, _ = predict(SUB, cal, OUT / "cal-mask.npy")
    return dice(mask, labels[:160])
scores = {name:score(recipe,.5) for name,recipe in recipes.items()}
winner = max(scores,key=scores.get)
recipes_tested = list(dict.fromkeys(["original",winner]))
sweep = {n:{t:(scores[n] if t == .5 else score(recipes[n],t)) for t in (.35,.40,.45,.50,.55,.60,.65)} for n in recipes_tested}
name, threshold = max(((n,t) for n in sweep for t in sweep[n]), key=lambda p:sweep[p[0]][p[1]])
print("calibration locked", scores, name, threshold, flush=True)
def summarize(sub):
    mask,_ = predict(sub,val,OUT/"full-mask.npy")
    return {"calibration":dice(mask[:160],labels[:160]),"audit":dice(mask[160:],labels[160:]),"dice":dice(mask,labels),"mask_sha256":hashlib.sha256(mask.tobytes()).hexdigest()}
control = summarize(OLD)
materialize(recipes[winner],.5)
average_only = summarize(SUB)
materialize(recipes[name],threshold)
best = summarize(SUB)
retain = best["audit"] > control["audit"] and best["dice"] > control["dice"]
report = dict(node=socket.gethostname(),recipes=recipes,calibration_scores_at_half=scores,threshold_scores=sweep,selected=name,threshold=threshold,control=control,weight_average_at_half=average_only,candidate=best,retain=retain)
archive_path = OUT / "full-hip-weight-average-fast.zip"
if retain:
    note = SUB / "training/review/weight-average.json"
    note.write_text(json.dumps(dict(recipe=recipes[name],threshold=threshold,input_weights="unpacked FP32 folded model exports",head_bias_delta=-math.log(threshold/(1-threshold))),indent=2))
    shutil.copy2(__file__,note.with_suffix(".py"))
    with (SUB/"training/README.md").open("a") as f:
        f.write("\nFinal deployed weights incorporate the offline combination and final-layer bias adjustment recorded in review/weight-average.json. The runtime comparator remains zero logits.\n")
    with zipfile.ZipFile(archive_path,"w",zipfile.ZIP_DEFLATED) as archive:
        for file in sorted((OUT / "candidate").rglob("*")):
            if file.is_file() and "__pycache__" not in file.parts:
                archive.write(file,file.relative_to(OUT/"candidate"))
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        archive.extractall(OUT/"verify")
    SUB = OUT/"verify/submission"
    assert summarize(SUB) == best
    report["archive_sha256"] = hashlib.sha256(archive_path.read_bytes()).hexdigest()
source = ROOT / "outputs/slurm-1144808/public400.npy"
times = {"original":[],"candidate":[]}
hashes = {}
for run in range(6):
    order = [("original",OLD),("candidate",SUB)]
    for key,sub in (order if run % 2 == 0 else reversed(order)):
        mask,seconds = predict(sub,source,OUT/(key+"-400.npy"))
        assert mask.shape == (400,128,128)
        digest = hashlib.sha256(mask.tobytes()).hexdigest()
        assert hashes.setdefault(key,digest) == digest
        times[key].append(seconds)
report.update(times=times,means={k:statistics.mean(v) for k,v in times.items()},three_run_means={k:[statistics.mean(v[:3]),statistics.mean(v[3:])] for k,v in times.items()})
(OUT/"results.json").write_text(json.dumps(report,indent=2))
print("DONE",json.dumps(report),flush=True)
