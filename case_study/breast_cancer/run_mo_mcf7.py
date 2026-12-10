"""Multi-objective breast-cancer refinement from a prior batch (MCF7).

Uses ``config_mo_mcf7.json``: ``start_from_batch`` + ``start_top_n``, and
``multi_objective`` on Cell line = MCF7 (whole score + MCF7 subset score).
``export_same=True`` writes the full first Pareto front at the end of each seed.

Edit the knobs below, then::

    python boolmore/case_study/breast_cancer/run_mo_mcf7.py

NAV CSV columns come from ``nav_columns`` in the config JSON.
"""

from __future__ import annotations

from boolmore.runner import run_batch

# --- session knobs ---
CONFIG = "case_study/breast_cancer/config_mo_mcf7.json"
RUN_NAME = None  # None → UTC timestamp folder under RUNS_ROOT
RUNS_ROOT = "case_study/breast_cancer/runs"
SEEDS = list(range(30))
CORE = 4

CONFIG_OVERRIDES: dict = {}
PARAMETER_OVERRIDES: dict = {}
# ---------------------


if __name__ == "__main__":
    run_batch(
        CONFIG,
        seeds=SEEDS,
        core=CORE,
        run_name=RUN_NAME,
        runs_root=RUNS_ROOT,
        config_overrides=CONFIG_OVERRIDES or None,
        parameter_overrides=PARAMETER_OVERRIDES or None,
        export_same=True,
    )
