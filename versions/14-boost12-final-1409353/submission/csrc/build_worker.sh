#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
inc=$(python3 -c 'import sysconfig;print(sysconfig.get_path("include"))')
/usr/bin/gcc -O3 -fPIC -shared -pthread -I"$inc" overlap_entry.c -ldl -o ../_dec_entry.abi3.so
mkdir -p ../bin
/public/software/compiler/gcc-12.2.0/bin/gcc -O3 -march=znver2 -ffp-contract=off -fno-math-errno -pthread -Wl,--export-dynamic overlap_worker.c prepare_light.c -ldl -lm -o ../bin/infer_worker
