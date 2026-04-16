#!/bin/bash
#SBATCH --job-name=hoptb
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=normal
#SBATCH --time=24:00:00 

julia --project=../.. \
    ../../scdm2hoptb/calc_property.jl \
    --data-dir . \
    --calc-job band