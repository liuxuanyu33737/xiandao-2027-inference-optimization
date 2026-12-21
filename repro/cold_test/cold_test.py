#!/usr/bin/env python3
"""Best-effort cold-start measurement of the final candidate package.

Only the extracted final package files and the public-400 input file are
evicted from the Linux page cache before the first measured child.  Python,
NumPy, system, DTK and GPU driver caches are deliberately left alone.
"""
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LXY = Path(os.environ.get("XIADAO_WORK_ROOT", "/path/to/lxy"))
ROOT = LXY / "repro/full_20261220"
HERE = ROOT / "repro/cold_test"
PKG = HERE / "pkg" / "submission"
OUT = HERE / "outputs"
PUBLIC = LXY / "outputs/slurm-1144808/public400.npy"
VAL = ROOT / "02_final_inference/val320.npy"
LABEL = LXY / "data/label.npy"
SPLIT = PKG / "training" / "split.json"
ZIP = LXY / "experiments/latency_20261201/sprint13b-cw-1414380.zip"
RESULT = HERE / "cold_test_result.json"

EXPECTED_ZIP_SHA = "a0e345e212a686dcf25d558b71021c405f52cd67bb29f6093cb94123898d6d66"
EXPECTED_PUBLIC_SHA = "982c8512f8bb2ff8a6f909ea90c60f198c4b936ea08d6e2ca94079d3310b68f2"
EXPECTED_VAL_DICE = 0.7072117204372899
ENTRY = (
    'import sys;from submission.main import main;'
    'main(sys.argv[1],sys.argv[2],"cuda:0")'
)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(1024 * 1024)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def meminfo():
    keep = ("MemTotal", "MemFree", "MemAvailable", "Cached", "Buffers")
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.split(":", 1)[0] in keep:
            out[line.split(":", 1)[0]] = line.split(":", 1)[1].strip()
    return out


def fincore(paths):
    cmd = ["fincore", "-J", "-b", "-o", "PAGES,RES,FILE", *[str(p) for p in paths]]
    run = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if run.returncode:
        raise RuntimeError("fincore failed: " + run.stderr[-800:])
    data = json.loads(run.stdout)
    rows = []
    for row in data.get("fincore", []):
        rows.append({
            "file": row.get("file"),
            "pages": int(str(row.get("pages", "0"))),
            "res": int(str(row.get("res", "0"))),
        })
    return rows


def cache_summary(rows):
    return {
        "files": len(rows),
        "total_pages": sum(row["pages"] for row in rows),
        "total_res_bytes": sum(row["res"] for row in rows),
        "nonzero": [row for row in rows if row["pages"]],
    }


def evict(paths):
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def run_child(inp, dest, timeout=45):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        dest.unlink()
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(PKG.parent)
    cmd = [sys.executable, "-c", ENTRY, str(inp), str(dest)]
    t0 = time.monotonic_ns()
    run = subprocess.run(
        cmd, cwd=str(LXY), env=env, capture_output=True, timeout=timeout
    )
    elapsed_ms = (time.monotonic_ns() - t0) * 1e-6
    return {
        "ms": elapsed_ms,
        "exit_code": run.returncode,
        "stdout_tail": run.stdout[-2000:].decode("utf-8", "replace"),
        "stderr_tail": run.stderr[-4000:].decode("utf-8", "replace"),
        "output_path": str(dest),
        "output_exists": dest.exists(),
    }


def dice(mask, labels):
    m = mask.astype(bool)
    g = labels.astype(bool)
    tp = int((m & g).sum())
    return 2.0 * tp / float(m.sum() + g.sum())


def main():
    result = {
        "test": "best-effort cold-start final candidate, public-400, 3 fresh Python processes",
        "started_at": stamp(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "node": socket.gethostname(),
        "user": os.environ.get("USER"),
        "target_zip": str(ZIP),
        "package": str(PKG),
        "expected": {
            "zip_sha256": EXPECTED_ZIP_SHA,
            "public_mask_sha256": EXPECTED_PUBLIC_SHA,
            "val320_dice": EXPECTED_VAL_DICE,
        },
        "limitations": [
            "Only extracted final package files and public400.npy are evicted from Linux page cache.",
            "Python/NumPy runtime, system libraries, DTK, GPU driver and kernel/GPU caches are not cleared.",
            "A fresh node is chosen in the Slurm script to reduce residual platform caches, but this is not a full-node cold-cache proof.",
            "This is a diagnostic 3-run assessment starting cold, not the official hidden-set score and not a replacement for the historical 47.395 ms.",
        ],
    }
    try:
        zip_sha = sha_file(ZIP)
        result["zip_sha256"] = zip_sha
        if zip_sha != EXPECTED_ZIP_SHA:
            raise RuntimeError(f"ZIP hash mismatch: {zip_sha}")
        if not (PKG / "main.py").is_file():
            raise RuntimeError(f"package not extracted: {PKG}")
        if not PUBLIC.is_file():
            raise RuntimeError(f"public input missing: {PUBLIC}")
        OUT.mkdir(parents=True, exist_ok=True)
        result["meminfo_before"] = meminfo()

        targets = sorted(p for p in PKG.rglob("*") if p.is_file())
        targets.append(PUBLIC)
        result["cache_targets"] = {
            "count": len(targets),
            "bytes": sum(p.stat().st_size for p in targets),
        }

        os.sync()
        before = fincore(targets)
        (HERE / "cache_before.json").write_text(
            json.dumps(before, ensure_ascii=False, indent=2) + "\n"
        )
        evict(targets)
        after = fincore(targets)
        if cache_summary(after)["total_pages"]:
            time.sleep(1.0)
            os.sync()
            evict([Path(row["file"]) for row in after if row["pages"]])
            after = fincore(targets)
        (HERE / "cache_after.json").write_text(
            json.dumps(after, ensure_ascii=False, indent=2) + "\n"
        )
        result["cache"] = {
            "method": "os.posix_fadvise(POSIX_FADV_DONTNEED) after os.sync()",
            "before": cache_summary(before),
            "after": cache_summary(after),
            "cleared_to_zero": cache_summary(after)["total_pages"] == 0,
            "python_runtime_cleared": False,
            "system_dtk_gpu_caches_cleared": False,
        }
        print("CACHE_BEFORE", json.dumps(result["cache"]["before"]), flush=True)
        print("CACHE_AFTER", json.dumps(result["cache"]["after"]), flush=True)

        runs = []
        for i in range(3):
            rec = run_child(PUBLIC, OUT / f"public_{i}.npy")
            rec["index"] = i + 1
            runs.append(rec)
            print("RUN", i + 1, json.dumps(rec, ensure_ascii=False), flush=True)
            if rec["exit_code"] != 0:
                break
        result["runs"] = runs
        if len(runs) != 3 or any(r["exit_code"] != 0 for r in runs):
            raise RuntimeError("timed child failed")

        times = [r["ms"] for r in runs]
        result["public_times_ms"] = times
        result["public_mean3_ms"] = sum(times) / len(times)
        result["public_first_ms"] = times[0]
        result["public_warm2_mean_ms"] = sum(times[1:]) / 2.0
        result["public_mask_hashes"] = []
        for i in range(3):
            mask = np.load(OUT / f"public_{i}.npy")
            if mask.shape != (400, 128, 128) or mask.dtype != np.uint8:
                raise RuntimeError(f"bad public output {i}: {mask.shape} {mask.dtype}")
            result["public_mask_hashes"].append(sha_bytes(mask.tobytes()))
        result["public_mask_sha256"] = result["public_mask_hashes"][0]
        result["public_mask_ok"] = (
            len(set(result["public_mask_hashes"])) == 1
            and result["public_mask_sha256"] == EXPECTED_PUBLIC_SHA
        )

        if SPLIT.is_file() and VAL.is_file():
            split = json.loads(SPLIT.read_text())
            ids = split["val"]
            labels = np.load(LABEL, mmap_mode="r")[ids] > 0.5
            val_rec = run_child(VAL, OUT / "val320.npy")
            print("VAL_RUN", json.dumps(val_rec, ensure_ascii=False), flush=True)
            if val_rec["exit_code"] != 0:
                raise RuntimeError("val320 child failed")
            val_mask = np.load(OUT / "val320.npy")
            result["val320"] = {
                "dice": dice(val_mask, labels),
                "expected_dice": EXPECTED_VAL_DICE,
                "shape": list(val_mask.shape),
                "dtype": str(val_mask.dtype),
                "mask_sha256": sha_bytes(val_mask.tobytes()),
            }
        else:
            result["val320"] = {"skipped": "split.json or val320.npy missing"}

        result["success"] = bool(
            result.get("public_mask_ok")
            and result.get("val320", {}).get("dice", 0) > 0.7
        )
        print("MEAN3_MS", result["public_mean3_ms"], flush=True)
        print("PUBLIC_OK", result["public_mask_ok"], flush=True)
        print("VAL_DICE", result["val320"].get("dice"), flush=True)
    except BaseException:
        result["success"] = False
        result["error"] = traceback.format_exc()[-5000:]
        raise
    finally:
        result["finished_at"] = stamp()
        result["meminfo_after"] = meminfo()
        RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        print("COLD_RESULT", json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
