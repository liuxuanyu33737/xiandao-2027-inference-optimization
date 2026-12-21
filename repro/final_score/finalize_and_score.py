#!/usr/bin/env python3
"""Export the trainer checkpoint, deploy its 320-tuned threshold, and score it.

This script is intended to run inside the same allocation/environment as the
student training job.  It leaves the source package and the trainer untouched,
and writes only under 02_final_inference/.
"""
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
TARGET = FINAL / "student"
DATA = LXY / "data"

OLD_THRESHOLD = "-3.7309575081e-01f"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(cmd, cwd, log):
    print("+", " ".join(str(x) for x in cmd), flush=True)
    r = subprocess.run(
        [str(x) for x in cmd],
        cwd=str(cwd),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    Path(log).write_text(r.stdout or "", encoding="utf-8")
    if r.returncode:
        print((r.stdout or "")[-5000:], flush=True)
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r.stdout or ""


def dice_from_mask(mask, labels):
    m = mask.astype(bool)
    g = labels.astype(bool)
    tp = int((m & g).sum())
    return 2.0 * tp / float(m.sum() + g.sum())


def main():
    ckpt = REPRO / "cw.pt"
    cw_json = REPRO / "cw.json"
    assert ckpt.exists(), ckpt
    assert cw_json.exists(), cw_json
    cw = json.loads(cw_json.read_text())
    print("cw.json", json.dumps(cw, indent=2), flush=True)
    prob = float(cw["score"][1])
    logit = float(np.float32(math.log(prob / (1.0 - prob))))
    print(f"tuned probability={prob:.15f} logit={logit:.15f}", flush=True)

    FINAL.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        raise SystemExit(f"refusing to overwrite existing target: {TARGET}")

    # Export from the trained checkpoint.  export() copies the source package and
    # runs the six build scripts, but does not rebuild libhsa_engine.so itself.
    run(
        [sys.executable, PACK / "training/reproduce.py", "export", TARGET, ckpt],
        TRAIN,
        FINAL / "export.log",
    )

    # Deploy the threshold into the final-path C++ engines.  The compiled
    # host_early/host_overlap paths are not used by submission.main.
    new_threshold = format(logit, ".10e") + "f"
    for rel in ("csrc/native/engine.cpp", "csrc/native/engine_reference.cpp"):
        path = TARGET / rel
        text = path.read_text()
        count = text.count(OLD_THRESHOLD)
        print(f"{rel}: old threshold occurrences={count}", flush=True)
        if count != 1:
            raise SystemExit(f"unexpected threshold occurrences in {rel}: {count}")
        path.write_text(text.replace(OLD_THRESHOLD, new_threshold))

    # The final path is built by build_thunk.sh (engine.cpp + overlapped queue),
    # not by the legacy build_native_all.sh script.  Rebuild exactly the final
    # engine and the reference engine with the new threshold.
    run(["bash", TARGET / "csrc/build_thunk.sh"], TARGET, FINAL / "thunk.log")
    run(["bash", TARGET / "csrc/build_reference.sh"], TARGET, FINAL / "reference.log")

    model_sha = sha((TARGET / "weights/model.bin").read_bytes())
    meta = json.loads((TARGET / "THRESHOLD.json").read_text())
    meta.update(
        {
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
        }
    )
    (TARGET / "THRESHOLD.json").write_text(json.dumps(meta, indent=2) + "\n")

    # Build the validation input in the exact order used for calibration:
    # train split followed by the 320-image val split (see reproduce.inputs()).
    split = json.loads((PACK / "training/split.json").read_text())
    ids = split["val"]
    assert len(ids) == 320, len(ids)
    labels = np.load(DATA / "label.npy", mmap_mode="r")[ids] > 0.5
    val_path = FINAL / "val320.npy"
    np.save(
        val_path,
        np.ascontiguousarray(
            np.load(DATA / "data.npy", mmap_mode="r")[ids], dtype="<f4"
        ),
    )
    public_path = LXY / "outputs/slurm-1144808/public400.npy"
    assert val_path.exists() and public_path.exists()

    # Use the same fresh-process timing path as the previous candidate.
    sys.path.insert(0, str(LXY / "experiments/latency_20261201"))
    os.chdir(str(LXY))
    import mentor12_native as MN

    result = {
        "job": os.environ.get("SLURM_JOB_ID"),
        "training": {
            "epoch": int(cw["epoch"]),
            "cal": cw.get("cal"),
            "score": cw.get("score"),
            "audit": cw.get("audit"),
            "threshold_probability": prob,
            "threshold_logit_float32": logit,
        },
        "model_sha256": model_sha,
        "public_path": str(public_path),
        "val_path": str(val_path),
    }

    # Baseline (the previous cw package) and final package on the same node.
    for label, pkg in (("baseline_cw", PACK), ("final_student", TARGET / "submission")):
        val_mask, val_ms = MN.once(pkg, val_path, f"{label}_val320.npy")
        val_dice = dice_from_mask(val_mask, labels)
        times, hashes, masks = [], [], []
        x = np.load(val_path, mmap_mode="r").shape
        for i in range(6):
            m, ms = MN.once(pkg, public_path, f"{label}_public_{i}.npy")
            assert m.shape == (400, 128, 128) and m.dtype == np.uint8
            times.append(ms)
            hashes.append(sha(m.tobytes()))
            masks.append(m)
        same = all(s == hashes[0] for s in hashes)
        row = {
            "val_shape": list(x),
            "val_dice": val_dice,
            "val_ms": val_ms,
            "public_times_ms": times,
            "public_mean3_ms": float(np.mean(times[:3])),
            "public_mean6_ms": float(np.mean(times)),
            "public_median6_ms": float(np.median(times)),
            "public_hashes": hashes,
            "public_same_mask": bool(same),
        }
        if label == "final_student":
            # The final output file path from the last fresh run is the same
            # path checked by once(); keep a copy and its hash for the record.
            shutil.copyfile(
                MN.D / "final_student_public_5.npy", FINAL / "final_public400.npy"
            )
            row["final_public_sha256"] = sha((FINAL / "final_public400.npy").read_bytes())
        result[label] = row
        (FINAL / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(label, json.dumps(row, indent=2), flush=True)

    print("FINAL_RESULT", json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
