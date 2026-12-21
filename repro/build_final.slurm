#!/bin/bash
#SBATCH --partition=hx1hdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=dcu:1
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH --job-name=repro-final
#SBATCH --output=build-%j.log
set -euo pipefail
test "$(id -un)" = [SELF_ACCOUNT]
ROOT=[REMOTE_WORK_ROOT]/repro/full_20261220
PY=[REMOTE_WORK_ROOT]/.venv-dcu/bin/python
cd "$ROOT/repro/final_score"
module load compiler/gcc/12.2.0 compiler/dtk/25.04.2
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export TMPDIR="$ROOT/repro/final_export/tmp-$SLURM_JOB_ID"
mkdir -p "$TMPDIR" "$ROOT/repro/final_export"
echo "SOURCE_SUBMISSION=$ROOT/repro/final_score/submission"
echo "SOURCE_STUDENT=$(sha256sum submission/training/student.pt | awk '{print $1}')"
echo "SOURCE_RECIPE=$(sha256sum submission/training/teacher_recipe.json | awk '{print $1}')"
echo "SOURCE_REPRODUCE=$(sha256sum submission/training/reproduce.py | awk '{print $1}')"
echo "BUILD_START $(date -Is)"
srun "$PY" submission/training/reproduce.py export "$ROOT/repro/final_export/submission"
echo "BUILD_DONE $(date -Is)"
cd "$ROOT/repro/final_export/submission"
sha256sum lib/*.so lib/*.hsaco weights/model.bin bin/infer_worker _dec_entry.abi3.so | tee "$ROOT/repro/final_export/build_hashes.txt"
