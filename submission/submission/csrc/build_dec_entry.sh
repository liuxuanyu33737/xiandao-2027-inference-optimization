#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
bash build_worker.sh
