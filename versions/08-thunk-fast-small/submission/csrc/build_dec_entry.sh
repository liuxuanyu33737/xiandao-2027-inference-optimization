#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
inc=$(python3 -c 'import sysconfig;print(sysconfig.get_path("include"))')
/usr/bin/gcc -O3 -fPIC -shared -pthread -I"$inc" dec_entry.c -L../lib -lprepare_cpu -ldl -Wl,-rpath,'$ORIGIN/lib' -o ../_dec_entry.abi3.so
