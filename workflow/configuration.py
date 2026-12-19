"""Canonical selection presets, with compatibility for archived A/B configurations."""
import copy

# These fields belong to retired stages, or are ignored by the fixed native
# selection solver. Historical JSON remains readable without propagating them.
INACTIVE = {'baseline', 'mlwf_restarts', 'semicore_min_bands',
            'target_orbitals', 'mlwf_wannier_seconds', 'mlwf_wannier_iterations', 'scdm_frozen_halfwidth'}


def active_config(config):
    """Strip inactive selection fields without changing numerical solver inputs."""
    active = {key: copy.deepcopy(value) for key, value in config.items()
              if key not in INACTIVE and not key.startswith(('disentangle_', 'window_search'))}
    active.setdefault('init_gauge', 'single')
    return active


def preset(config, name):
    legacy = {'reference': 'A', 'expanded': 'B'}[name]
    if name in config and legacy in config:
        raise ValueError(f'Use {name} or legacy {legacy}, not both')
    value = config.get(name, config.get(legacy))
    return None if value is None else active_config(value)


SUBSPACE_OPT_KEYS = (
    'subspace_opt_mode',
    'subspace_opt_lambda',
    'subspace_opt_prox',
    'subspace_opt_alpha',
    'subspace_opt_iters',
    'subspace_opt_seconds',
    'subspace_opt_outer_pad_eV',
    'subspace_opt_lambda_scale',
    'subspace_opt_tail_weight',
    'subspace_opt_omega_weight',
    'subspace_opt_tail_split',
    'subspace_opt_min_omega_i_per_wann',
    'subspace_opt_freeze_targets_when_extra',
    'subspace_opt_post_mlwf',
    'subspace_opt_post_mlwf_iters',
    'subspace_opt_post_mlwf_seconds',
    'subspace_opt_optimizer',
    'subspace_opt_require_extra_capacity',
    'subspace_opt_keep_pre_joint',
    'subspace_opt_coverage_miss_weight',
    'subspace_opt_coverage_spur_weight',
    'subspace_opt_coverage_tau_eV',
    'subspace_opt_dos_weight',
    'subspace_opt_dos_n_samples',
    'subspace_opt_dos_tau_eV',
    'subspace_opt_proj_miss_weight',
)


def extract_subspace_opt(config):
    """Extract and validate top-level subspace_opt_* parameters for forwarding."""
    unknown = sorted(k for k in config if k.startswith('subspace_opt_') and k not in SUBSPACE_OPT_KEYS)
    if unknown:
        raise ValueError(f'Unknown subspace_opt parameter(s): {", ".join(unknown)}')
    out = {k: copy.deepcopy(config[k]) for k in SUBSPACE_OPT_KEYS if k in config}
    if 'subspace_opt_mode' in out and out['subspace_opt_mode'] not in ('none', 'damped_smv', 'joint_manifold', 'split_joint_manifold', 'tail_joint_manifold'):
        raise ValueError(f"Invalid subspace_opt_mode: {out['subspace_opt_mode']}")
    if 'subspace_opt_optimizer' in out and out['subspace_opt_optimizer'] not in ('cg', 'lbfgs'):
        raise ValueError(f"Invalid subspace_opt_optimizer: {out['subspace_opt_optimizer']}")
    if 'subspace_opt_require_extra_capacity' in out and type(out['subspace_opt_require_extra_capacity']) is not bool:
        raise ValueError('subspace_opt_require_extra_capacity must be boolean')
    if 'subspace_opt_keep_pre_joint' in out and type(out['subspace_opt_keep_pre_joint']) is not bool:
        raise ValueError('subspace_opt_keep_pre_joint must be boolean')
    return out
