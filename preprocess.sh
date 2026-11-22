#!/bin/bash
#SBATCH --job-name=preprocessing
#SBATCH --account=rrg-yihuang-ad
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --ntasks=1
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "Usage: sbatch run_rrtmg_year.sh YEAR" >&2
    exit 1
fi

YEAR="$1"

module purge
module load StdEnv/2023
module load python/3.11
module load cuda/12.2
module load mpi4py/4.1.0
module load scipy-stack
module load cdo

source ~/venv/bin/activate

if ! command -v rrtmg_lw >/dev/null; then
    echo "rrtmg_lw is not on PATH" >&2
    exit 1
fi

python preprocessing.py --data_dir data/rrtmg --output_dir data/preprocessed $YEAR
