#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
/usr/bin/gcc -O2 -fPIC -shared -pthread -DENABLE_HINT=0 -DTOUCH_MODE=4 \
 queue_prefault.c -Wl,--no-as-needed -L"$DTKROOT/lib" -lhsa-runtime64 \
 -Wl,--as-needed -ldl -Wl,-rpath,"$DTKROOT/lib" -o ../lib/libqueue_prefault.so
