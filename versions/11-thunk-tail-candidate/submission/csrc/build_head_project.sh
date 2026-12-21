#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
"$DTKROOT/hip/bin/hipcc" --genco --offload-arch=gfx936 -O3 head_project.hip -o head_project.bundle
"$DTKROOT/llvm/bin/clang-offload-bundler" -unbundle -type=o -targets=hipv4-amdgcn-amd-amdhsa--gfx936 -input=head_project.bundle -output=../lib/head_project.hsaco
python3 generate_head_manifest.py
