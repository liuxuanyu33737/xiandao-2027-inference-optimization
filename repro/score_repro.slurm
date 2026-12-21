#!/bin/bash
#SBATCH --partition=hx1hdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH --job-name=repro-score
#SBATCH --output=score-%j.log
set -euo pipefail
test "$(id -un)" = [SELF_ACCOUNT]
ROOT=[REMOTE_WORK_ROOT]/repro/full_20261220
cd "$ROOT/repro/final_export"
module load compiler/gcc/12.2.0 compiler/dtk/25.04.2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$ROOT/repro/final_export/tmp-$SLURM_JOB_ID"
mkdir -p "$TMPDIR"
srun [REMOTE_WORK_ROOT]/.venv-dcu/bin/python "$ROOT/repro/score_repro.py"
