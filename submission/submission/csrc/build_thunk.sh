#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
gcc_path=/public/software/compiler/gcc-12.2.0/bin/gcc
"$gcc_path" -O3 -march=znver2 -ffp-contract=off -fno-math-errno -fPIC -shared -pthread -DMAP_INPUT=1 prepare_light.c -lm -o ../lib/libprepare_cpu.so
/usr/bin/gcc -O2 -fPIC -pthread -DENABLE_HINT=0 -DTOUCH_MODE=4 -c queue_prefault.c -o native/pages.o
pkg=$(cd .. && pwd)
/public/software/compiler/gcc-12.2.0/bin/g++ -std=c++17 -DNATIVE_AGENT_FENCE -O3 -static-libstdc++ -Wl,--exclude-libs,ALL -Wl,-Bsymbolic-functions -Wl,--as-needed -ffunction-sections -fdata-sections -Wl,--gc-sections -fvisibility=hidden -fvisibility-inlines-hidden -fno-semantic-interposition -Wl,--exclude-libs,ALL -Wl,--as-needed -fPIC -shared -pthread -I/opt/hyhal/include native/engine.cpp native/pages.o /opt/hyhal/lib/libhsakmt.a /opt/hyhal/lib/libhylog.a -L/opt/hyhal/lib -lhydrm -lnuma -ldl -lrt -lm -L"$pkg/lib" -Wl,-rpath,'$ORIGIN' -Wl,-rpath,/opt/hyhal/lib -o ../lib/libhsa_engine.so
bash build_dec_entry.sh
