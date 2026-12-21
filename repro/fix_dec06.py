#!/usr/bin/env python3
"""Rebuild dec06 with its GPU object extraction step and remeasure it."""
import json
import os
import sys
from pathlib import Path

import numpy as np

import replay_stages as R


def main():
    stage = R.STAGES / "dec06-fast-small"
    orig = stage / "orig" / "submission"
    src = stage / "src" / "submission"
    if not orig.is_dir() or not src.is_dir():
        raise SystemExit("missing dec06 stage extraction")
    split = json.loads(R.SPLIT.read_text())
    ids = split["val"]
    labels = np.load(R.DATA / "label.npy", mmap_mode="r")[ids] > 0.5
    outpath = R.OUT / "replay_results.json"
    out = json.loads(outpath.read_text())
    row = out["stages"]["dec06-fast-small"]

    before = R.artifacts(orig)
    R.clean_built(src, keep_model=False)
    steps = [
        ["bash", "csrc/build.sh", "gfx936"],
        ["bash", "csrc/native/extract_gpu.sh"],
        ["bash", "csrc/build_under100.sh"],
        ["bash", "csrc/build_dec_entry.sh"],
    ]
    try:
        for i, cmd in enumerate(steps):
            R.run(cmd, src, stage / ("fix_build_%02d.log" % i))
        after = R.artifacts(src)
        row.pop("error", None)
        row.pop("traceback", None)
        row.update({
            "build_steps": steps,
            "artifacts_original": before,
            "artifacts_source": after,
            "source_matches_original_artifacts": before == after,
            "build_ok": True,
        })
        os.chdir(str(R.LXY))
        sys.path.insert(0, str(R.LXY / "experiments/latency_20261201"))
        import mentor12_native as MN

        orow = R.measure("dec06-fix", "orig", orig, labels, MN)
        srow = R.measure("dec06-fix", "src", src, labels, MN)
        oval, opub = R.strip_masks(orow)
        sval, spub = R.strip_masks(srow)
        row["original"] = orow
        row["source"] = srow
        row["mask_equal_val"] = bool(np.array_equal(oval, sval))
        row["mask_equal_public"] = bool(np.array_equal(opub, spub))
        row["measure_ok"] = True
        row["note"] = "dec06 requires build.sh -> native/extract_gpu.sh -> csrc/build_under100.sh -> build_dec_entry.sh"
        print("DEC06_FIX", row["original"]["public_mean6_ms"], row["source"]["public_mean6_ms"],
              row["mask_equal_val"], row["mask_equal_public"], flush=True)
    except Exception as exc:
        row["measure_ok"] = False
        row["error"] = "%s: %s" % (type(exc).__name__, exc)
        raise
    finally:
        out["stages"]["dec06-fast-small"] = row
        outpath.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print("DEC06_FIX_WRITTEN", outpath, flush=True)


if __name__ == "__main__":
    main()
