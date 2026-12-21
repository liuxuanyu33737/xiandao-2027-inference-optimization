#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")/reference_gpu"
"$DTKROOT/hip/bin/hipcc" --genco --offload-arch=gfx936 -std=c++17 -O3 model_features.hip -o reference.bundle
"$DTKROOT/llvm/bin/clang-offload-bundler" -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx936 -input=reference.bundle -output=../../lib/model_reference.hsaco
"$DTKROOT/llvm/bin/llvm-readobj" --notes ../../lib/model_reference.hsaco > metadata.txt
python3 generate.py
cp manifest.inc ../native/manifest_reference.inc
