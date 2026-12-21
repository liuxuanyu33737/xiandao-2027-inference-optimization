#!/usr/bin/env python3
"""Rebuild and measure the early inference chain on [SELF_ACCOUNT].

Stages are extracted into throw-away work directories.  The archived zips are
never modified.  Every timing is a fresh child Python process from parent
spawn to child exit, including imports, input load, inference, output write and
cleanup.  Public timings use the team's 400-image public input used in the
early reports; Dice uses the official validation indices 1280:1600.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
import traceback
import zipfile

import numpy as np

LXY = Path(os.environ.get("XIADAO_WORK_ROOT", "/path/to/lxy"))
REPRO = LXY / "repro/full_20261220"
OUT = REPRO / "repro/early_chain"
WORK = OUT / "work"
VAL = REPRO / "repro/official_baseline/input320.npy"
LABEL = REPRO / "repro/official_baseline/label320.npy"
PUBLIC = LXY / "outputs/slurm-1144808/public400.npy"
OFFICIAL_ZIP = REPRO / "repro/official_baseline/official_baseline.zip"
RUNNER = OUT / "run_one.py"

STAGES = [
    {
        "tag": "official-batch16",
        "zip": OFFICIAL_ZIP,
        "variants": ["orig"],
        "build": [],
        "patch": None,
        "note": "official template package; batch 16; reference weights",
    },
    {
        "tag": "official-batch32",
        "zip": OFFICIAL_ZIP,
        "variants": ["src"],
        "build": [],
        "patch": "batch32",
        "note": "reconstructed from official source by BATCH_SIZE 16 -> 32; historical batch32 archive absent",
    },
    {
        "tag": "hip-candidate",
        "zip": LXY / "outputs/slurm-1144808/hip-candidate.zip",
        "variants": ["orig", "src"],
        "build": [["bash", "csrc/build.sh", "gfx936"]],
        "patch": None,
        "note": "batch 32; all conv through HIP; torch host",
    },
    {
        "tag": "native-hip-specialized",
        "zip": LXY / "outputs/slurm-1145979/native-hip-specialized.zip",
        "variants": ["orig", "src"],
        "build": [["bash", "csrc/build.sh", "gfx936"]],
        "patch": None,
        "note": "batch 32; pure native HIP U-Net; no torch",
    },
    {
        "tag": "early-cpu",
        "zip": LXY / "experiments/early_cpu_20261125/retained/full-hip-queue-prefault-early-cpu.zip",
        "variants": ["orig", "src"],
        "build": [
            ["bash", "csrc/build.sh", "gfx936"],
            ["bash", "csrc/build_queue_prefault.sh"],
            ["bash", "csrc/build_early.sh"],
        ],
        "patch": None,
        "note": "Nov25 early CPU preparation overlap; control/early candidate around 183-186 ms in reports",
    },
    {
        "tag": "hsa-system-direct",
        "zip": LXY / "experiments/hsa_direct_20261125/retained/full-hsa-system-direct.zip",
        "variants": ["orig", "src"],
        "build": [
            ["bash", "csrc/build.sh", "gfx936"],
            ["bash", "csrc/native/extract_gpu.sh"],
            ["bash", "csrc/build_native_all.sh"],
        ],
        "patch": None,
        "note": "Nov25 direct HSA system dispatch; supplied model.hsaco verified",
    },
    {
        "tag": "under100-full",
        "zip": LXY / "experiments/under100_20261125/retained/full-direct.zip",
        "variants": ["orig", "src"],
        "build": [
            ["bash", "csrc/build.sh", "gfx936"],
            ["bash", "csrc/native/extract_gpu.sh"],
            ["bash", "csrc/build_under100.sh"],
        ],
        "patch": None,
        "note": "Nov25 full model; lightweight prepare + merged queue helper",
    },
    {
        "tag": "under100-small17",
        "zip": LXY / "experiments/under100_20261125/retained/small17-direct.zip",
        "variants": ["orig", "src"],
        "build": [
            ["bash", "csrc/build.sh", "gfx936"],
            ["bash", "csrc/native/extract_gpu.sh"],
            ["bash", "csrc/build_under100.sh"],
        ],
        "patch": None,
        "note": "Nov25 16.8万 parameter student; 99.723 ms in report",
    },
    {
        "tag": "dec06-fast-small",
        "zip": LXY / "experiments/latency_20261201/dec06-fast-small.zip",
        "variants": ["orig", "src"],
        "build": [
            ["bash", "csrc/build.sh", "gfx936"],
            ["bash", "csrc/native/extract_gpu.sh"],
            ["bash", "csrc/build_under100.sh"],
            ["bash", "csrc/build_dec_entry.sh"],
        ],
        "patch": None,
        "note": "Dec06 fast small; report says combination small model 86.402 and simplified entry 82.000",
    },
]


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_runner():
    text = '''import sys
from pathlib import Path
root = Path(sys.argv[1]).resolve()  # submission/ directory
sys.path.insert(0, str(root))
sys.path.insert(0, str(root.parent))
from submission.main import main
main(sys.argv[2], sys.argv[3], sys.argv[4])
'''
    RUNNER.write_text(text, encoding="utf-8")


def run(cmd, cwd, log, timeout=2400):
    print("+", " ".join(cmd), "(cwd=%s)" % cwd, flush=True)
    with open(log, "w", encoding="utf-8") as f:
        try:
            p = subprocess.run(
                cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT,
                text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            f.write("\nTIMEOUT\n")
            raise
    if p.returncode:
        tail = Path(log).read_text(encoding="utf-8", errors="replace")[-5000:]
        print(tail, flush=True)
        raise RuntimeError("command failed (%d): %s" % (p.returncode, cmd))


def artifacts(pkg):
    result = {}
    for p in sorted(pkg.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg).as_posix()
        if rel.endswith((".so", ".hsaco")) or rel.startswith("weights/"):
            result[rel] = sha_file(p)
    return result


def clean_built(pkg):
    removed = []
    for p in sorted(pkg.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg).as_posix()
        if rel.endswith((".so", ".hsaco")) or rel.endswith("native/queue.o"):
            removed.append(rel)
            p.unlink()
    return removed


def dice(mask, labels):
    m = mask.astype(bool)
    g = labels.astype(bool)
    tp = int((m & g).sum())
    denom = int(m.sum()) + int(g.sum())
    return 2.0 * tp / float(denom) if denom else 0.0


def call(pkg, inp, outp, timeout=2400):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = "4"
    env["OPENBLAS_NUM_THREADS"] = "4"
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    t0 = time.perf_counter()
    p = subprocess.run(
        [sys.executable, str(RUNNER), str(pkg), str(inp), str(outp), "cuda:0"],
        cwd=str(pkg.parent), env=env, capture_output=True, text=True, timeout=timeout,
    )
    elapsed = time.perf_counter() - t0
    return elapsed, p


def measure(pkg, labels, stage, variant):
    row = {"variant": variant, "package": str(pkg)}
    # validation 320: one full-process run is enough for Dice and mask equality
    val_out = stage / variant / "val320_mask.npy"
    val_out.parent.mkdir(parents=True, exist_ok=True)
    t, p = call(pkg, VAL, val_out)
    row["val_ms"] = t * 1000.0
    row["val_exit"] = p.returncode
    row["val_stdout"] = p.stdout[-2000:]
    row["val_stderr"] = p.stderr[-2000:]
    if p.returncode:
        raise RuntimeError("validation run failed rc=%d: %s" % (p.returncode, p.stderr[-2000:]))
    mask = np.load(val_out, allow_pickle=False)
    if mask.shape != labels.shape or mask.dtype != np.uint8:
        raise RuntimeError("unexpected validation output shape/dtype: %s %s" % (mask.shape, mask.dtype))
    row["val_shape"] = list(mask.shape)
    row["val_dtype"] = str(mask.dtype)
    row["val_unique"] = [int(x) for x in np.unique(mask)[:8]]
    row["val_dice"] = dice(mask, labels)
    row["val_sha"] = sha_bytes(mask.tobytes())
    val_mask = mask.copy()

    # public 400: six fresh-process runs, as in the earlier source replay
    times, hashes = [], []
    pub_mask = None
    for i in range(6):
        out = stage / variant / ("pub400_%d.npy" % i)
        t, p = call(pkg, PUBLIC, out)
        if p.returncode:
            raise RuntimeError("public run %d failed rc=%d: %s" % (i, p.returncode, p.stderr[-2000:]))
        m = np.load(out, allow_pickle=False)
        if m.shape != (400, 128, 128) or m.dtype != np.uint8:
            raise RuntimeError("unexpected public output shape/dtype: %s %s" % (m.shape, m.dtype))
        times.append(t * 1000.0)
        hashes.append(sha_bytes(m.tobytes()))
        pub_mask = m.copy()
        out.unlink()
    row["public_times_ms"] = times
    row["public_mean6_ms"] = float(np.mean(times))
    row["public_median6_ms"] = float(np.median(times))
    row["public_hashes"] = hashes
    row["public_same_mask"] = bool(all(h == hashes[0] for h in hashes))
    row["public_shape"] = list(pub_mask.shape)
    row["public_dtype"] = str(pub_mask.dtype)
    row["public_sha"] = hashes[-1]
    np.save(stage / variant / "val_mask.npy", val_mask)
    np.save(stage / variant / "public_mask.npy", pub_mask)
    row["_val_mask"] = val_mask
    row["_pub_mask"] = pub_mask
    return row


def strip(row):
    return row.pop("_val_mask", None), row.pop("_pub_mask", None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    write_runner()
    labels = np.load(LABEL, allow_pickle=False).astype(bool)
    assert labels.shape == (320, 128, 128), labels.shape

    out = {
        "task": "early inference chain source replay: official baseline -> dec06 fast small",
        "job": os.environ.get("SLURM_JOB_ID"),
        "account": "[SELF_ACCOUNT]",
        "node": os.environ.get("SLURMD_NODENAME") or socket.gethostname(),
        "protocol": (
            "fresh child Python process per run from parent start to child exit; "
            "includes imports, input load, normalization, inference, output write and normal exit"
        ),
        "val_input": str(VAL),
        "val_split": "official data indices 1280:1600 (320)",
        "public_input": str(PUBLIC),
        "public_count": 400,
        "stages": {},
    }
    outpath = OUT / "early_chain_results.json"
    batch16_masks = None
    for spec in STAGES:
        tag = spec["tag"]
        stage = WORK / tag
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        row = {
            "tag": tag,
            "zip": str(spec["zip"]),
            "zip_sha256": sha_file(spec["zip"]) if spec["zip"].exists() else None,
            "note": spec["note"],
            "variants": spec["variants"],
            "build_steps": spec["build"],
            "patch": spec["patch"],
            "build_ok": bool(not spec["build"]),
            "error": None,
        }
        try:
            if not spec["zip"].exists():
                raise RuntimeError("missing zip: %s" % spec["zip"])
            with zipfile.ZipFile(spec["zip"]) as z:
                z.extractall(stage / "orig")
            if not (stage / "orig/submission").is_dir():
                raise RuntimeError("archive has no submission/")
            row["model_sha256"] = {
                p.relative_to(stage / "orig/submission").as_posix(): sha_file(p)
                for p in sorted((stage / "orig/submission/weights").glob("*"))
                if p.is_file()
            }
            if "orig" in spec["variants"]:
                row["artifacts_original"] = artifacts(stage / "orig/submission")
                r = measure(stage / "orig/submission", labels, stage, "orig")
                oval, opub = strip(r)
                row["original"] = r
                if tag == "official-batch16":
                    batch16_masks = (oval, opub)
                print("MEASURED", tag, "orig", row["original"]["public_mean6_ms"],
                      row["original"]["val_dice"], flush=True)

            if "src" in spec["variants"]:
                shutil.copytree(stage / "orig", stage / "src")
                src = stage / "src/submission"
                if spec["patch"] == "batch32":
                    text = (src / "main.py").read_text(encoding="utf-8")
                    if "BATCH_SIZE = 16" not in text:
                        raise RuntimeError("BATCH_SIZE = 16 not found in official main.py")
                    text = text.replace("BATCH_SIZE = 16", "BATCH_SIZE = 32", 1)
                    (src / "main.py").write_text(text, encoding="utf-8")
                if spec["build"]:
                    row["removed_built_files"] = clean_built(src)
                    for i, cmd in enumerate(spec["build"]):
                        if not (src / cmd[1]).exists():
                            raise RuntimeError("missing build script: %s" % cmd[1])
                        run(cmd, src, stage / ("build_%02d.log" % i))
                    row["build_ok"] = True
                row["artifacts_source"] = artifacts(src)
                if "artifacts_original" in row:
                    row["source_matches_original_artifacts"] = (
                        row["artifacts_original"] == row["artifacts_source"]
                    )
                r = measure(src, labels, stage, "src")
                sval, spub = strip(r)
                row["source"] = r
                if tag == "official-batch32" and batch16_masks is not None:
                    row["mask_equal_batch16"] = {
                        "val": bool(np.array_equal(batch16_masks[0], sval)),
                        "public": bool(np.array_equal(batch16_masks[1], spub)),
                    }
                print("MEASURED", tag, "src", row["source"]["public_mean6_ms"],
                      row["source"]["val_dice"], flush=True)

            if row.get("original") and row.get("source"):
                # masks were already stripped above; compare from saved files
                a = np.load(stage / "orig/val_mask.npy")
                b = np.load(stage / "src/val_mask.npy")
                ap = np.load(stage / "orig/public_mask.npy")
                bp = np.load(stage / "src/public_mask.npy")
                row["mask_equal"] = {
                    "val": bool(np.array_equal(a, b)),
                    "public": bool(np.array_equal(ap, bp)),
                }
        except Exception as exc:
            row["error"] = "%s: %s" % (type(exc).__name__, exc)
            row["traceback"] = traceback.format_exc()
            print("STAGE FAILED", tag, row["error"], flush=True)
        out["stages"][tag] = row
        outpath.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("WROTE", tag, "ok", bool(row.get("source") or row.get("original")), flush=True)

    print("EARLY_CHAIN_DONE", outpath, flush=True)


if __name__ == "__main__":
    main()
