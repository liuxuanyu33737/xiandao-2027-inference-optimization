#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
host_object=$(mktemp "${TMPDIR:-.}/host-XXXXXX.o")
trap 'rm -f "$host_object"' EXIT
/usr/bin/g++ -std=c++17 -O3 -pthread -fPIC -c host_overlap.cpp -o "$host_object"
"${DTKROOT:?Load DTK}/bin/hipcc" --offload-arch="${1:?Pass DCU architecture}" -x hip -std=c++17 -O3 -pthread -fPIC -shared unet_np.hip -x none "$host_object" -Wl,--version-script=exports.map -o ../lib/libinput_overlap.so
