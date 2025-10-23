#!/bin/bash

#SBATCH --job-name=LRG_small_debug
#SBATCH --output=/global/cfs/cdirs/desi/users/hanyuz/projects/hod-variation/logs/%x_%j.log
#SBATCH --error=/global/cfs/cdirs/desi/users/hanyuz/projects/hod-variation/logs/%x_%j.err
#SBATCH --qos=debug
#SBATCH --account=desi
#SBATCH --time=30:00
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=128
#SBATCH -C cpu

export OMP_NUM_THREADS=64

module load python
conda deactivate
conda activate /global/common/software/desi/users/hanyuz/conda_env/test
module load cray-mpich

cd /global/cfs/cdirs/desi/users/hanyuz/projects/hod-variation

srun -n 16 -c 128 python scripts/run_pocomc.py --config configs/LRG_small_debug.yaml
