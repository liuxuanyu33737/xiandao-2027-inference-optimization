#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
/usr/bin/g++ -std=c++17 -O3 -pthread -fPIC -shared prepare_cpu.cpp -Wl,-rpath,/public/software/compiler/gcc-12.2.0/lib64 -o ../lib/libprepare_cpu.so
/usr/bin/g++ -std=c++17 -O3 -pthread -fPIC -shared host_early.cpp -L../lib -lprepare_cpu -linput_overlap -Wl,-rpath,'$ORIGIN' -o ../lib/libearly_host.so
