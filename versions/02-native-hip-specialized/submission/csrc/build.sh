#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
"${DTKROOT:?Load the DTK module first}/bin/hipcc" --offload-arch="${1:?Pass the DCU architecture}" -x hip -std=c++17 -O3 -fPIC -shared unet.hip conv2d.hip -o libunet.so
