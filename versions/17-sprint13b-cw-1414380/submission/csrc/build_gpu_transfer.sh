#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
"$DTKROOT/hip/bin/hipcc" --genco --offload-arch=gfx936 -ffp-contract=off -O3 kmt_copy.hip -o transfer.bundle
"$DTKROOT/llvm/bin/clang-offload-bundler" -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx936 -input=transfer.bundle -output=../lib/transfer.hsaco
python3 generate_thunk_manifest.py
