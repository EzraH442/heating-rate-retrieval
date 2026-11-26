#!/bin/bash
#SBATCH --job-name=fnn-band-ablation
#SBATCH --account=rrg-yihuang-ad
# One FNN per excluded RRTMG band, with at most four staging concurrently.
#SBATCH --array=1-16%4
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=4:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

module purge
module load StdEnv/2023
module load python/3.11
module load cuda/12.2
module load mpi4py/4.1.0
module load scipy-stack
module load cdo
module load httpproxy

source ~/venv/bin/activate

python train.py --epochs 1 "$@" \
    --model fnn \
    --excluded_band "$SLURM_ARRAY_TASK_ID"
