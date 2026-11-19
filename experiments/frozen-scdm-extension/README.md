# Frozen SCDM extension

Read PLAN.md for the fixed protocol. All numeric outputs belong under
`$AW_DATA/frozen-scdm-extension-20261119`, outside Git. Commands below require
`source /home/public/dftcourse3/liwensheng/software/autowannier-research/env.sh` and run through PBS on w003.

`run.py select GaS` evaluates the nine registered direct-SCDM configurations on
the development set. `run.py compare GaS` then compares the frozen winner with
and without frozen completion and the optional stable gauge. Input receipt and
full AO block layout are checked before each phase. MoS2/SnSe2 require the Mac
transfer script first; existing ZrS2/MoTe2 parameters are fixed.

The opt-in `scdm_frozen_gauge="reselect"` selects common columns from the
completed subspace in orthonormal AO coordinates, then takes the polar factor.
It changes the gauge only. Default `"legacy"` retains the earlier weighted-Xi
alignment and raises on numerical rank loss. Reselection instead bypasses that
alignment; its singular values are retained in the audit.

`run.py mlwf MATERIAL --gauge frozen-reselect` runs the registered seeds after
freezing the chosen gauge. `use_MLWF=true` permits square unitary rotations only;
the final projector and exact frozen-state inclusion are explicitly checked.
Convergence is distinct from improvement in interpolation error. A negative
spread or gradient above 1e3 stops subsequent seeds for that material.

`submit.py NAME 'COMMAND' ...` archives the current committed revision and
submits a finite task; it refuses overwrites. Wait for an exit receipt of zero
and inspect scientific diagnostics before submitting the next phase.
