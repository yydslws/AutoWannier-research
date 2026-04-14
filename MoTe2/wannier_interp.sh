#!/bin/bash
#SBATCH --job-name=wannier_interp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --partition=normal
#SBATCH --exclude=node8,node20,node22,node26,node16
#SBATCH --time=168:00:00 

/home/xuerj/miniconda3/envs/wannier/bin/python /mnt/e/benyan/SCDM/scdm/wannier_interp.py \
    --deeph_dir /mnt/e/benyan/SCDM/scdm/MoTe2/preprocessed \
    --scdm_dir /mnt/e/benyan/SCDM/scdm/MoTe2/scdm
