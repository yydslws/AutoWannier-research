#!/bin/bash

SCDM_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${1:-.}"

julia --project=$SCDM_ROOT \
    $SCDM_ROOT/scdm2hoptb/calc_property.jl \
    --data-dir $DATA_DIR