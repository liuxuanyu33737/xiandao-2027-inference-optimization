#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
/usr/bin/g++ -std=c++17 -O3 -pthread -fPIC -shared csrc/prepare_cpu.cpp -Wl,-rpath,/public/software/compiler/gcc-12.2.0/lib64 -o lib/libprepare_cpu.so
bash csrc/build_queue_prefault.sh
bash csrc/native/build.sh
