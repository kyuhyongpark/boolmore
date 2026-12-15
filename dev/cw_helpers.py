"""Deprecated shim — use :mod:`boolmore.backends.cubewalkers` instead.

Kept so older ``dev/`` notebooks that ``from cw_helpers import ...`` keep
working. New code should import from the installed package::

    from boolmore.backends.cubewalkers import require_cubewalkers, ...
"""

from __future__ import annotations

import warnings

warnings.warn(
    "boolmore.dev.cw_helpers is deprecated; import from "
    "boolmore.backends.cubewalkers instead",
    DeprecationWarning,
    stacklevel=2,
)

from boolmore.backends.cubewalkers import *  # noqa: F403
from boolmore.backends.cubewalkers import (  # noqa: F401
    DEFAULT_BOOT_CHUNK,
    DEFAULT_N_BOOT,
    DEFAULT_SEED,
    DEFAULT_THREADS_PER_BLOCK,
    align_walker_nav,
    bnet_rules_for_cubewalkers,
    bootstrap_se,
    c_safe_name_map,
    clamps_to_experiment,
    diff_from_boot,
    diff_summary,
    format_timings,
    make_model_namer,
    node_names_from_bnet_rules,
    remap_clamps,
    remap_nav_names,
    require_cubewalkers,
    rewrite_bnet_rules_for_cubewalkers,
    simulate_mean_nav,
    simulate_walker_nav,
)
