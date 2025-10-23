#!/bin/bash

#SBATCH --job-name=LRG_z0_base_opt
#SBATCH --output=/global/cfs/cdirs/desi/users/hanyuz/projects/hod-variation/logs/%x_%j.log
#SBATCH --error=/global/cfs/cdirs/desi/users/hanyuz/projects/hod-variation/logs/%x_%j.err
#SBATCH --qos=regular
#SBATCH --account=desi
#SBATCH --time=12:00:00
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=128
#SBATCH -C cpu

export OMP_NUM_THREADS=64

module load python
conda deactivate
conda activate hod_variation
module load cray-mpich

cd /global/cfs/cdirs/desi/users/hanyuz/projects/hod-variation

srun -n 4 -c 128 python scripts/run_optimize_cmaes.py --config configs/LRG/z0_base.yaml
