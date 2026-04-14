#!/bin/bash
#PBS -N band
#PBS -l nodes=1:ppn=24
#PBS -l walltime=24:00:00
#PBS -j oe
#PBS -q cmt
cd ${PBS_O_WORKDIR}

/home/tangzc/julia-166/julia-1.6.6/bin/julia /home/lihe/DeepH-pack/deeph/inference/dense_calc.jl --input_dir ./ --output_dir ./ --config ./band_config.json
