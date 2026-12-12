"""Pure-Python Wannierization core: k-mesh, SCDM/PDWF initialization, spread, Stiefel/Grassmann optimization, and W90 export."""

from .export import (
    compute_ws_cells,
    eval_hr_bloch,
    read_wannier_hr,
    read_wannier_tb,
    verify_hr_roundtrip,
    write_centres_xyz,
    write_wannier_hr,
    write_wannier_tb,
)
from .init import (
    detect_isolated_manifold,
    detect_semicore_exclusion,
    frozen_complete,
    frozen_indices,
    pdwf_init,
    scdm_init,
    scdm_weights,
    select_columns,
    select_pdwf_projector_sets,
)
from .kmesh import (
    KPoint,
    Neighbor,
    build_kpoints,
    clamp_overlaps,
    compute_b_stencil,
    construct_kmesh,
    midpoint_overlap,
)
from .optimize import (
    optimize_damped_smv,
    optimize_joint_manifold,
    optimize_mlwf,
)
from .spread import (
    compute_omega_i,
    compute_spread_and_grad,
    per_orbital_spreads,
    project_stiefel_tangent,
    retract_stiefel,
)

__all__ = [
    "KPoint",
    "Neighbor",
    "build_kpoints",
    "clamp_overlaps",
    "compute_b_stencil",
    "compute_omega_i",
    "compute_spread_and_grad",
    "compute_ws_cells",
    "construct_kmesh",
    "detect_isolated_manifold",
    "detect_semicore_exclusion",
    "eval_hr_bloch",
    "frozen_complete",
    "frozen_indices",
    "midpoint_overlap",
    "optimize_damped_smv",
    "optimize_joint_manifold",
    "optimize_mlwf",
    "pdwf_init",
    "per_orbital_spreads",
    "project_stiefel_tangent",
    "read_wannier_hr",
    "read_wannier_tb",
    "retract_stiefel",
    "scdm_init",
    "scdm_weights",
    "select_columns",
    "select_pdwf_projector_sets",
    "verify_hr_roundtrip",
    "write_centres_xyz",
    "write_wannier_hr",
    "write_wannier_tb",
]
