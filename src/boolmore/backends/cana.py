"""Optional CANA backend helpers for per-edge canalization metrics.

CANA is imported lazily inside call sites. Install with::

    pip install 'boolmore[cana]'
    # or, if transitive deps need TestPyPI::
    pip install --extra-index-url https://test.pypi.org/simple/ \\
      "cana @ git+https://github.com/CASCI-lab/CANA.git@chores/python314"

Usage::

    from boolmore.backends.cana import (
        require_cana,
        edge_metrics_from_bnet,
        edge_metrics_for_network,
        METRICS,
    )
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_EPS = 1e-12

_CANA_HELP = """
cana is not installed. Install with:
  pip install 'boolmore[cana]'
  # or:
  pip install --extra-index-url https://test.pypi.org/simple/ \\
    "cana @ git+https://github.com/CASCI-lab/CANA.git@chores/python314"
""".strip()

METRICS = (
    "activity",
    "normalized_activity",
    "edge_effectiveness",
    "relative_edge_effectiveness",
)

METRIC_TITLES = {
    "activity": "Activity",
    "normalized_activity": "Normalized activity",
    "edge_effectiveness": "Edge effectiveness",
    "relative_edge_effectiveness": "Relative edge effectiveness",
}


def require_cana():
    """Import CANA and return ``BooleanNetwork``. Raises ``SystemExit`` if missing."""
    try:
        from cana.boolean_network import BooleanNetwork
    except ImportError as exc:
        raise SystemExit(f"{_CANA_HELP}\n\nOriginal error: {exc}") from exc
    return BooleanNetwork


def _share_normalize(values: Sequence[float]) -> list[float]:
    """Divide values by their sum; return zeros if the sum is ~0."""
    total = math.fsum(values)
    if total <= _EPS:
        return [0.0] * len(values)
    return [v / total for v in values]


def edge_metrics_for_network(
    bn: Any,
) -> dict[str, dict[tuple[str, str], float]]:
    """Return metric → {(source, target): value} for wired edges only.

    Parameters
    ----------
    bn
        A CANA ``BooleanNetwork`` instance.

    Notes
    -----
    Skips constant nodes (``k <= 0``) and nodes whose ``input_names`` /
    metric vector lengths disagree with ``k``. Emits warnings to stdout
    for those skips so batch callers can keep running.
    """
    out: dict[str, dict[tuple[str, str], float]] = {m: {} for m in METRICS}
    for node in bn.nodes:
        if node.k <= 0:
            continue
        try:
            sources = list(node.input_names())
        except Exception as exc:  # noqa: BLE001 - keep batch running
            print(f"warning: input_names failed for {node.name}: {exc}")
            continue
        if len(sources) != node.k:
            print(
                f"warning: {node.name}: len(input_names)={len(sources)} "
                f"!= k={node.k}; skipping"
            )
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            activities = list(node.activities())
            effectiveness = list(node.edge_effectiveness(bound="mean"))
        if len(activities) != node.k or len(effectiveness) != node.k:
            print(f"warning: metric length mismatch for {node.name}; skipping")
            continue
        norm_act = _share_normalize(activities)
        rel_eff = _share_normalize(effectiveness)
        target = node.name
        for src, a, na, e, re_ in zip(
            sources, activities, norm_act, effectiveness, rel_eff
        ):
            key = (src, target)
            out["activity"][key] = float(a)
            out["normalized_activity"][key] = float(na)
            out["edge_effectiveness"][key] = float(e)
            out["relative_edge_effectiveness"][key] = float(re_)
    return out


def edge_metrics_from_bnet(
    path: Path | str,
) -> dict[str, dict[tuple[str, str], float]]:
    """Load a ``.bnet`` via CANA and return per-edge metrics.

    Calls :func:`require_cana` so a missing install fails with a clear
    message. Prefer calling :func:`require_cana` once up front in batch
    loops.
    """
    BooleanNetwork = require_cana()
    bn = BooleanNetwork.from_file(str(path))
    return edge_metrics_for_network(bn)
