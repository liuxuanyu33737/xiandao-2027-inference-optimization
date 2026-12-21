#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
pkg=$(cd .. && pwd)
/usr/bin/gcc -O2 -fPIC -pthread -DENABLE_HINT=0 -DTOUCH_MODE=4 -c queue_reference.c -o native/queue_reference.o
/usr/bin/g++ -std=c++17 -O3 -fPIC -shared -pthread -I"$DTKROOT/include" native/engine_reference.cpp native/queue_reference.o -ldl -L"$DTKROOT/lib" -lhsa-runtime64 -L"$pkg/lib" -lprepare_cpu -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$DTKROOT/lib" -o ../lib/libhsa_reference.so
