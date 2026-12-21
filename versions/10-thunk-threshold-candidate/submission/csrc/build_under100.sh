#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
/public/software/compiler/gcc-12.2.0/bin/gcc -O3 -march=znver2 -ffp-contract=off -fno-math-errno -fPIC -shared -pthread -DMAP_INPUT=1 prepare_light.c -lm -o ../lib/libprepare_cpu.so
/usr/bin/gcc -O2 -fPIC -pthread -DENABLE_HINT=0 -DTOUCH_MODE=4 -c queue_prefault.c -o native/queue.o
bash native/build.sh
