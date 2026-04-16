#!/bin/bash
#SBATCH --job-name=hoptb_shift
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --partition=normal
#SBATCH --time=24:00:00 

julia --project=../.. \
    ../../scdm2hoptb/calc_property.jl \
    --data-dir . \
    --calc-job shift \
    --alpha 1 \
    --beta 1 \
    --gamma 1 \
    --nkmesh-shift 108 \
    --omega-min 0.0 \
    --omega-max 5.0 \
    --omega-npts 100 \
    --epsilon 0.02