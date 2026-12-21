#!/bin/bash
#SBATCH --partition=hx1hdnormal
#SBATCH --nodelist=[NODE-037]
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=14G
#SBATCH --time=01:00:00
#SBATCH --job-name=cold070
#SBATCH --output=[REMOTE_WORK_ROOT]/repro/full_20261220/repro/cold_test/slurm-%j-cold.log
set -euo pipefail
test "$(id -un)" = [SELF_ACCOUNT]

HERE=[REMOTE_WORK_ROOT]/repro/full_20261220/repro/cold_test
ZIP=[REMOTE_WORK_ROOT]/experiments/latency_20261201/sprint13b-cw-1414380.zip
cd "$HERE"

module load compiler/gcc/12.2.0 compiler/dtk/25.04.2
export OMP_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export TMPDIR="$HERE/tmp-$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "$HERE/outputs"

test "$(sha256sum "$ZIP" | awk '{print $1}')" = "a0e345e212a686dcf25d558b71021c405f52cd67bb29f6093cb94123898d6d66"
rm -rf "$HERE/pkg" "$HERE/outputs"
mkdir -p "$HERE/pkg" "$HERE/outputs"
unzip -q "$ZIP" -d "$HERE/pkg"
test -f "$HERE/pkg/submission/main.py"

srun [REMOTE_WORK_ROOT]/.venv-dcu/bin/python "$HERE/cold_test.py"
