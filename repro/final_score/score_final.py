#!/usr/bin/env python3
"""Finalize the already-exported student package at the previous cw threshold
and measure it on the 320 validation set and the public 400 input."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np

LXY = Path(os.environ.get("XIADAO_WORK_ROOT", "/path/to/lxy"))
ROOT = LXY / "repro/full_20261220"
TRAIN = ROOT / "repro/final_score"
PACK = TRAIN / "submission"
REPRO = TRAIN / "boost12_reproduction"
FINAL = ROOT / "02_final_inference"
TARGET = FINAL / "student" / "submission"
DATA = LXY / "data"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(cmd, cwd, log):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    r = subprocess.run([str(x) for x in cmd], cwd=str(cwd),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    Path(log).write_text(r.stdout or "", encoding="utf-8")
    if r.returncode:
        print((r.stdout or "")[-5000:], flush=True)
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r.stdout or ""


def dice_from_mask(mask, labels):
    m = mask.astype(bool); g = labels.astype(bool)
    tp = int((m & g).sum())
    return 2.0 * tp / float(m.sum() + g.sum())


def main():
    assert TARGET.is_dir(), TARGET
    assert (TARGET / "csrc/build_thunk.sh").is_file()
    old = json.loads((PACK / "THRESHOLD.json").read_text())
    prob = float(old["threshold_probability"])
    logit = float(old["threshold_logit_float32"])
    assert abs(logit - float(np.float32(math.log(prob / (1.0 - prob))))) < 1e-6
    print(f"using previous calibrated threshold probability={prob:.16f} logit={logit:.16f}", flush=True)

    cur = float(json.loads((TARGET / "THRESHOLD.json").read_text())["threshold_logit_float32"])
    cur_s = format(cur, ".10e") + "f"
    new_s = format(logit, ".10e") + "f"
    for rel in ("csrc/native/engine.cpp", "csrc/native/engine_reference.cpp"):
        path = TARGET / rel
        text = path.read_text()
        count = text.count(cur_s)
        print(f"{rel}: current threshold {cur_s} occurrences={count}", flush=True)
        if count != 1:
            raise SystemExit(f"unexpected threshold occurrences in {rel}: {count}")
        path.write_text(text.replace(cur_s, new_s))

    run(["bash", TARGET / "csrc/build_thunk.sh"], TARGET, FINAL / "thunk_final_threshold.log")
    run(["bash", TARGET / "csrc/build_reference.sh"], TARGET, FINAL / "reference_final_threshold.log")

    model_sha = sha((TARGET / "weights/model.bin").read_bytes())
    old_model_sha = sha((PACK / "weights/model.bin").read_bytes())
    assert model_sha == old_model_sha, (model_sha, old_model_sha)
    cw = json.loads((REPRO / "cw.json").read_text())
    meta = json.loads((TARGET / "THRESHOLD.json").read_text())
    meta.update({
        "name": "cw",
        "parameters": int(cw.get("parameters", 169010)),
        "epoch": int(cw["epoch"]),
        "training_seed": int(cw.get("seed", 19123)),
        "threshold_probability": prob,
        "threshold_logit_float32": logit,
        "sha256_model": model_sha,
        "comparison": ">",
        "input": "NHW float32",
        "output": "NHW uint8",
        "host": "w16c16_scope",
        "first_batch": 96,
        "gpu": "widepool",
    })
    (TARGET / "THRESHOLD.json").write_text(json.dumps(meta, indent=2) + "\n")

    split = json.loads((PACK / "training/split.json").read_text())
    ids = split["val"]
    assert len(ids) == 320
    labels = np.load(DATA / "label.npy", mmap_mode="r")[ids] > 0.5
    val_path = FINAL / "val320.npy"
    if not val_path.exists():
        np.save(val_path, np.ascontiguousarray(np.load(DATA / "data.npy", mmap_mode="r")[ids], dtype="<f4"))
    public_path = LXY / "outputs/slurm-1144808/public400.npy"
    assert val_path.exists() and public_path.exists()

    sys.path.insert(0, str(LXY / "experiments/latency_20261201"))
    os.chdir(str(LXY))
    import mentor12_native as MN

    result = {
        "job": os.environ.get("SLURM_JOB_ID"),
        "threshold_probability": prob,
        "threshold_logit_float32": logit,
        "model_sha256": model_sha,
        "old_model_sha256": old_model_sha,
        "weights_match_old": model_sha == old_model_sha,
        "cw_metrics": {"epoch": int(cw["epoch"]), "cal": cw.get("cal"), "score": cw.get("score"), "audit": cw.get("audit")},
        "old_threshold_source": str(PACK / "THRESHOLD.json"),
    }

    for label, pkg in (("baseline_cw", PACK), ("final_student", TARGET)):
        val_mask, val_ms = MN.once(pkg, val_path, f"{label}_val320.npy")
        val_dice = dice_from_mask(val_mask, labels)
        # One cold public run, one warm-up (not timed), then 6 timed fresh processes.
        cold_mask, cold_ms = MN.once(pkg, public_path, f"{label}_public_cold.npy")
        warm_mask, warm_ms = MN.once(pkg, public_path, f"{label}_public_warm.npy")
        times, hashes = [], []
        for i in range(6):
            m, ms = MN.once(pkg, public_path, f"{label}_public_{i}.npy")
            assert m.shape == (400, 128, 128) and m.dtype == np.uint8
            times.append(ms); hashes.append(sha(m.tobytes()))
        row = {
            "val_shape": list(np.load(val_path, mmap_mode="r").shape),
            "val_dice": val_dice,
            "val_ms": val_ms,
            "public_cold_ms": cold_ms,
            "public_warmup_ms": warm_ms,
            "public_times_ms": times,
            "public_mean3_ms": float(np.mean(times[:3])),
            "public_mean6_ms": float(np.mean(times)),
            "public_median6_ms": float(np.median(times)),
            "public_hashes": hashes,
            "public_same_mask": all(h == hashes[0] for h in hashes),
            "public_mask_sha256": hashes[0],
        }
        if label == "final_student":
            shutil.copyfile(MN.D / f"{label}_public_5.npy", FINAL / "final_public400.npy")
            row["final_public_sha256"] = sha((FINAL / "final_public400.npy").read_bytes())
        result[label] = row
        (FINAL / "result_final.json").write_text(json.dumps(result, indent=2) + "\n")
        print(label, json.dumps(row, indent=2), flush=True)

    print("FINAL_RESULT", json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
