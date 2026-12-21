#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=$(cd ../.. && pwd)
fat=$(mktemp "${TMPDIR:-.}/original-device-XXXXXX.bin")
trap 'rm -f "$fat"' EXIT
"$DTKROOT/llvm/bin/llvm-objcopy" --dump-section ".hip_fatbin=$fat" "$root/lib/libinput_overlap.so"
"$DTKROOT/llvm/bin/clang-offload-bundler" -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx936 -input="$fat" -output="$root/lib/model.hsaco"
"$DTKROOT/llvm/bin/llvm-readobj" --notes "$root/lib/model.hsaco" > metadata.txt
python3 generate.py
