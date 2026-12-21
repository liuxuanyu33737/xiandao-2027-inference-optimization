#!/usr/bin/env python3
"""Rebuild historical inference packages from source and compare to their zips.

Runs inside the [SELF_ACCOUNT] allocation.  Never modifies the archived zips or the
original package tree: every stage is extracted under repro/stages.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback
import zipfile
import numpy as np

LXY = Path(os.environ.get("XIADAO_WORK_ROOT", "/path/to/lxy"))
REPRO = LXY / "repro/full_20261220"
OUT = REPRO / "repro"
STAGES = OUT / "stages"
ZIPS = LXY / "experiments/latency_20261201"
SPLIT = REPRO / "repro/final_score/submission/training/split.json"
VAL = REPRO / "02_final_inference/val320.npy"
PUBLIC = LXY / "outputs/slurm-1144808/public400.npy"
DATA = LXY / "data"

STAGE_LIST = [
    "dec06-fast-small",
    "thunk-fast-small",
    "thunk-fast-next",
    "thunk-threshold-candidate",
    "thunk-tail-candidate",
    "thunk-startup-candidate",
    "thunk-pipeline-candidate",
    "boost12-final-1409353",
    "speed12-small-1410154",
    "sprint13-control-1413925",
    "sprint13b-cw-1414380",
]


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd, cwd, log, timeout=1200):
    print("+", " ".join(cmd), " (cwd=%s)" % cwd, flush=True)
    with open(log, "w", encoding="utf-8") as f:
        try:
            r = subprocess.run(
                cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT,
                text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            f.write("\nTIMEOUT\n")
            raise
    if r.returncode:
        tail = Path(log).read_text(encoding="utf-8", errors="replace")[-4000:]
        print(tail, flush=True)
        raise RuntimeError("command failed (%d): %s" % (r.returncode, cmd))
    return r.returncode


def artifacts(pkg):
    out = {}
    for p in sorted(pkg.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg).as_posix()
        if rel.endswith((".so", ".hsaco")) or rel == "bin/infer_worker" or rel == "weights/model.bin":
            out[rel] = sha_file(p)
    return out


def build_steps(tag):
    if tag == "dec06-fast-small":
        return [
            ["bash", "csrc/build.sh", "gfx936"],
            ["bash", "csrc/native/extract_gpu.sh"],
            ["bash", "csrc/build_under100.sh"],
            ["bash", "csrc/build_dec_entry.sh"],
        ]
    if tag == "thunk-fast-small":
        return [
            ["bash", "csrc/build_gpu_transfer.sh"],
            ["bash", "csrc/build_thunk.sh"],
            ["bash", "csrc/build_reference.sh"],
            ["bash", "csrc/build_dec_entry.sh"],
        ]
    if tag in (
        "thunk-fast-next", "thunk-threshold-candidate", "thunk-tail-candidate",
        "thunk-startup-candidate", "thunk-pipeline-candidate",
    ):
        return [
            ["bash", "csrc/build_model_features.sh"],
            ["bash", "csrc/build_gpu_transfer.sh"],
            ["bash", "csrc/build_head_project.sh"],
            ["bash", "csrc/build_reference_gpu.sh"],
            ["bash", "csrc/build_thunk.sh"],
            ["bash", "csrc/build_reference.sh"],
            ["bash", "csrc/build_worker.sh"],
        ]
    return [
        ["bash", "csrc/build_model_features.sh"],
        ["bash", "csrc/build_gpu_transfer.sh"],
        ["bash", "csrc/build_head_project.sh"],
        ["bash", "csrc/build_thunk.sh"],
        ["bash", "csrc/build_reference_gpu.sh"],
        ["bash", "csrc/build_reference.sh"],
    ]


def dice(mask, labels):
    m = mask.astype(bool)
    g = labels.astype(bool)
    tp = int((m & g).sum())
    return 2.0 * tp / float(m.sum() + g.sum())


def clean_built(pkg, keep_model=False):
    removed = []
    for p in sorted(pkg.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(pkg).as_posix()
        if p.match("*.so") or p.relative_to(pkg).as_posix() == "bin/infer_worker":
            removed.append(p.relative_to(pkg).as_posix())
            p.unlink()
        elif p.match("*.hsaco"):
            # thunk-fast-small ships the prebuilt model object without a
            # model_features.hip source; everything else rebuilds both.
            if keep_model and rel == "lib/model.hsaco":
                continue
            removed.append(p.relative_to(pkg).as_posix())
            p.unlink()
    return removed


def compile_transfer_only(pkg, stage):
    """Break the model.hsaco/transfer.hsaco manifest cycle with one compile."""
    csrc = pkg / "csrc"
    dtk = Path(os.environ["DTKROOT"])
    run([str(dtk / "hip/bin/hipcc"), "--genco", "--offload-arch=gfx936",
         "-ffp-contract=off", "-O3", "kmt_copy.hip", "-o", "transfer.bundle"],
        csrc, stage / "pre_transfer_hip.log")
    run([str(dtk / "llvm/bin/clang-offload-bundler"), "-unbundle", "-type=o",
         "-targets=hipv4-amdgcn-amd-amdhsa--gfx936",
         "-input=transfer.bundle", "-output=../lib/transfer.hsaco"],
        csrc, stage / "pre_transfer_bundle.log")


def measure(tag, label, pkg, labels, MN):
    row = {"package": str(pkg)}
    val_mask, val_ms = MN.once(pkg, str(VAL), "%s_%s_val.npy" % (tag, label))
    row["val_shape"] = list(val_mask.shape)
    row["val_dtype"] = str(val_mask.dtype)
    row["val_dice"] = dice(val_mask, labels)
    row["val_ms"] = val_ms
    times, hashes, masks = [], [], []
    for i in range(6):
        mask, ms = MN.once(pkg, str(PUBLIC), "%s_%s_pub_%d.npy" % (tag, label, i))
        times.append(ms)
        hashes.append(sha_bytes(mask.tobytes()))
        masks.append(mask)
    row["public_shape"] = list(masks[0].shape)
    row["public_dtype"] = str(masks[0].dtype)
    row["public_times_ms"] = times
    row["public_mean3_ms"] = float(np.mean(times[:3]))
    row["public_mean6_ms"] = float(np.mean(times))
    row["public_median6_ms"] = float(np.median(times))
    row["public_hashes"] = hashes
    row["public_same_mask"] = bool(all(h == hashes[0] for h in hashes))
    row["_val_mask"] = val_mask
    row["_pub_mask"] = masks[-1]
    return row


def strip_masks(row):
    v = row.pop("_val_mask", None)
    p = row.pop("_pub_mask", None)
    return v, p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    STAGES.mkdir(parents=True, exist_ok=True)
    split = json.loads(SPLIT.read_text())
    ids = split["val"]
    labels = np.load(DATA / "label.npy", mmap_mode="r")[ids] > 0.5
    assert len(ids) == 320 and VAL.exists() and PUBLIC.exists()

    sys.path.insert(0, str(LXY / "experiments/latency_20261201"))
    os.chdir(str(LXY))
    import mentor12_native as MN

    out = {
        "task": "same-weight / same-package source replay",
        "job": os.environ.get("SLURM_JOB_ID"),
        "val_path": str(VAL),
        "val_order": "split.json val indices, contiguous copy",
        "public_path": str(PUBLIC),
        "stages": {},
    }
    outpath = OUT / "replay_results.json"
    for tag in STAGE_LIST:
        zpath = ZIPS / (tag + ".zip")
        row = {
            "zip": str(zpath),
            "zip_sha256": sha_file(zpath) if zpath.exists() else None,
            "build_ok": False,
            "measure_ok": False,
        }
        stage = STAGES / tag
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        orig = stage / "orig"
        src = stage / "src"
        try:
            if not zpath.exists():
                raise RuntimeError("missing zip: %s" % zpath)
            with zipfile.ZipFile(zpath) as z:
                z.extractall(orig)
            if not (orig / "submission").is_dir():
                raise RuntimeError("no submission/ in archive")
            shutil.copytree(orig, src)
            before = artifacts(orig / "submission")
            model_sha = sha_file(orig / "submission/weights/model.bin")
            keep_model = tag == "thunk-fast-small"
            removed = clean_built(src / "submission", keep_model=keep_model)
            if (src / "submission/csrc/model_features.hip").exists():
                compile_transfer_only(src / "submission", stage)
            steps = build_steps(tag)
            missing = [c[1] for c in steps if not (src / "submission" / c[1]).exists()]
            if missing:
                raise RuntimeError("missing build scripts: %s" % missing)
            for i, cmd in enumerate(steps):
                run(cmd, src / "submission", stage / ("build_%02d.log" % i))
            row.update({
                "build_steps": steps,
                "removed_built_files": removed,
                "model_sha256": model_sha,
                "artifacts_original": before,
                "artifacts_source": artifacts(src / "submission"),
                "source_matches_original_artifacts": before == artifacts(src / "submission"),
                "build_ok": True,
            })
            # Measure original and rebuilt package on the same node.
            orow = measure(tag, "orig", orig / "submission", labels, MN)
            srow = measure(tag, "src", src / "submission", labels, MN)
            oval, opub = strip_masks(orow)
            sval, spub = strip_masks(srow)
            row["original"] = orow
            row["source"] = srow
            row["mask_equal_val"] = bool(np.array_equal(oval, sval))
            row["mask_equal_public"] = bool(np.array_equal(opub, spub))
            row["measure_ok"] = True
        except Exception as exc:
            row["error"] = "%s: %s" % (type(exc).__name__, exc)
            row["traceback"] = traceback.format_exc()
            print("STAGE FAILED", tag, row["error"], flush=True)
        out["stages"][tag] = row
        outpath.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        if row.get("measure_ok"):
            print("STAGE", tag, "orig_dice", row["original"]["val_dice"],
                  "src_dice", row["source"]["val_dice"],
                  "src_mean6", row["source"]["public_mean6_ms"],
                  "masks", row["mask_equal_val"], row["mask_equal_public"], flush=True)
        else:
            print("STAGE", tag, "FAILED", row.get("error"), flush=True)
    print("REPLAY_DONE", outpath, flush=True)


if __name__ == "__main__":
    main()
