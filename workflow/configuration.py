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
