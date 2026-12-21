#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
HSA_PACKAGE=$(cd ../.. && pwd)
/usr/bin/g++ -std=c++17 -O3  -fPIC -shared -pthread -I"$DTKROOT/include" engine.cpp queue.o -ldl -L"$DTKROOT/lib" -lhsa-runtime64 -L"$HSA_PACKAGE/lib" -lprepare_cpu -Wl,-rpath,'$ORIGIN' -Wl,-rpath,"$DTKROOT/lib" -o "$HSA_PACKAGE/lib/libhsa_engine.so"
