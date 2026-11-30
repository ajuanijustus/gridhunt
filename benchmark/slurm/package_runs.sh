#!/bin/bash
# Check the benchmark runs and package them for the Zenodo deposit (see benchmark/package_runs.py).
# Submit from the repository root through submit.sh; extra arguments go to package_runs.py:
#
#   bash benchmark/slurm/submit.sh benchmark/slurm/package_runs.sh benchmark/results/marl zenodo_upload
#   bash benchmark/slurm/submit.sh benchmark/slurm/package_runs.sh benchmark/results/marl zenodo_upload --no-models

#SBATCH --job-name=gridhunt-package
#SBATCH --time=0-04:00:00  # days-hours:minutes:seconds
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -e

RUNS="${1:?usage: submit.sh benchmark/slurm/package_runs.sh RUNS_DIR OUT_DIR [package_runs.py options]}"
OUT="${2:?usage: submit.sh benchmark/slurm/package_runs.sh RUNS_DIR OUT_DIR [package_runs.py options]}"
shift 2

source benchmark/slurm/activate.sh
echo "[$(date)] packaging ${RUNS} -> ${OUT} on $(hostname)"
python benchmark/package_runs.py --runs "${RUNS}" --out "${OUT}" "$@"
(cd "${OUT}" && sha256sum -c SHA256SUMS)
echo "[$(date)] done"
