#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
"$DTKROOT/hip/bin/hipcc" --genco --offload-arch=gfx936 -std=c++17 -O3 model_features.hip -o model_features.bundle
"$DTKROOT/llvm/bin/clang-offload-bundler" -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx936 -input=model_features.bundle -output=../lib/model.hsaco
"$DTKROOT/llvm/bin/llvm-readobj" --notes ../lib/model.hsaco > native/metadata.txt
python3 native/generate.py
python3 generate_thunk_manifest.py
