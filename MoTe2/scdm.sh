#!/bin/bash
#SBATCH --job-name=scdm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --partition=normal
#SBATCH --exclude=node8,node20,node22,node26,node16
#SBATCH --time=168:00:00 

julia --project=/mnt/e/benyan/SCDM/scdm \
    /mnt/e/benyan/SCDM/scdm/sparse_calc_scdm_frozen_band.jl \
    --deeph_dir /mnt/e/benyan/SCDM/scdm/MoTe2/preprocessed \
    --scdm_dir /mnt/e/benyan/SCDM/scdm/MoTe2/scdm \
    --config /mnt/e/benyan/SCDM/scdm/MoTe2/scdm/scdm_config.json
