#!/usr/bin/env python3
"""Verify the final package rebuilt from source against the original package."""
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

LXY = Path(os.environ.get("XIADAO_WORK_ROOT", "/path/to/lxy"))
ROOT = LXY / "repro/full_20261220"
BASE = ROOT / "repro/final_score/submission"
TARGET = ROOT / "repro/final_export/submission"
OUT = ROOT / "repro/final_export"
DATA = LXY / "data"
VAL = ROOT / "02_final_inference/val320.npy"
PUBLIC = LXY / "outputs/slurm-1144808/public400.npy"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def dice(mask, labels):
    m = mask.astype(bool)
    g = labels.astype(bool)
    tp = int((m & g).sum())
    return 2.0 * tp / float(m.sum() + g.sum())


def run_package(MN, label, pkg, labels):
    val_mask, val_ms = MN.once(pkg, VAL, f"{label}_val320.npy")
    val_dice = dice(val_mask, labels)
    cold_mask, cold_ms = MN.once(pkg, PUBLIC, f"{label}_public_cold.npy")
    warm_mask, warm_ms = MN.once(pkg, PUBLIC, f"{label}_public_warm.npy")
    times, hashes = [], []
    for i in range(6):
        m, ms = MN.once(pkg, PUBLIC, f"{label}_public_{i}.npy")
        assert m.shape == (400, 128, 128) and m.dtype == np.uint8
        times.append(ms)
        hashes.append(sha(m.tobytes()))
    assert all(h == hashes[0] for h in hashes)
    return {
        "val_shape": list(np.load(VAL, mmap_mode="r").shape),
        "val_dice": val_dice,
        "val_ms": val_ms,
        "val_mask_sha256": sha(val_mask.tobytes()),
        "public_cold_ms": cold_ms,
        "public_warmup_ms": warm_ms,
        "public_times_ms": times,
        "public_mean3_ms": float(np.mean(times[:3])),
        "public_mean6_ms": float(np.mean(times)),
        "public_median6_ms": float(np.median(times)),
        "public_mask_sha256": hashes[0],
        "public_same_mask": True,
    }


def main():
    assert TARGET.is_dir() and (TARGET / "csrc/build_thunk.sh").is_file(), TARGET
    assert (BASE / "THRESHOLD.json").is_file()
    base_threshold = json.loads((BASE / "THRESHOLD.json").read_text())
    target_threshold = json.loads((TARGET / "THRESHOLD.json").read_text())
    assert base_threshold == target_threshold, (base_threshold, target_threshold)
    split = json.loads((BASE / "training/split.json").read_text())
    ids = split["val"]
    assert len(ids) == 320
    labels = np.load(DATA / "label.npy", mmap_mode="r")[ids] > 0.5
    assert VAL.is_file() and PUBLIC.is_file()

    sys.path.insert(0, str(LXY / "experiments/latency_20261201"))
    os.chdir(str(LXY))
    import mentor12_native as MN

    result = {
        "job": os.environ.get("SLURM_JOB_ID"),
        "baseline": str(BASE),
        "target": str(TARGET),
        "threshold": base_threshold,
        "thresholds_equal": True,
        "source_hashes": {
            "reproduce.py": sha((BASE / "training/reproduce.py").read_bytes()),
            "student.pt": sha((BASE / "training/student.pt").read_bytes()),
            "teacher_recipe.json": sha((BASE / "training/teacher_recipe.json").read_bytes()),
        },
        "model_sha256": sha((TARGET / "weights/model.bin").read_bytes()),
        "baseline_model_sha256": sha((BASE / "weights/model.bin").read_bytes()),
        "model_equal": sha((TARGET / "weights/model.bin").read_bytes()) == sha((BASE / "weights/model.bin").read_bytes()),
    }
    for label, pkg in (("baseline", BASE), ("source_rebuilt", TARGET)):
        row = run_package(MN, label, pkg, labels)
        result[label] = row
        print(label, json.dumps(row, ensure_ascii=False, indent=2), flush=True)
    result["val_masks_equal"] = result["baseline"]["val_mask_sha256"] == result["source_rebuilt"]["val_mask_sha256"]
    result["public_masks_equal"] = result["baseline"]["public_mask_sha256"] == result["source_rebuilt"]["public_mask_sha256"]
    (OUT / "result_repro.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("REPRO_RESULT", json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
