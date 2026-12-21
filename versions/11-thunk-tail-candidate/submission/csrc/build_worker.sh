#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
inc=$(python3 -c 'import sysconfig;print(sysconfig.get_path("include"))')
/usr/bin/gcc -O3 -fPIC -shared -pthread -I"$inc" overlap_entry.c -ldl -o ../_dec_entry.abi3.so
mkdir -p ../bin
/usr/bin/gcc -O3 overlap_worker.c -ldl -o ../bin/infer_worker
