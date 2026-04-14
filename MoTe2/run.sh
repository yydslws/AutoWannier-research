#!/bin/bash

cd /mnt/e/benyan/SCDM/frozen_band/MoTe2/

julia --project=/mnt/e/benyan/SCDM/frozen_band /mnt/e/benyan/SCDM/frozen_band/sparse_calc_scdm_frozen_band.jl --input_dir /mnt/e/benyan/SCDM/frozen_band/MoTe2/preprocessed --output_dir . --config scdm_config.json
