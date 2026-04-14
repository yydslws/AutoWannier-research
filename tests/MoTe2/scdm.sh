#!/bin/bash
#SBATCH --job-name=scdm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --partition=normal
#SBATCH --exclude=node8,node20,node22,node26,node16
#SBATCH --time=168:00:00 

julia --project=../../scdm \
    ../../scdm/sparse_calc_scdm_frozen_band.jl \
    --deeph_dir ./preprocessed \
    --scdm_dir ./scdm \
    --config ./scdm/scdm_config.json
