"""Shared CubeWalkers trajectory cache for batch analysis scripts.

Caches full-node walker-mean trajectories under
``analysis/models/logs/traj_cache/<batch_run_id>/`` so later scripts can
reuse the same delayed-drug simulations.

Each file is keyed by cell line, drug, model stem, and simulation
parameters. Metadata stores the clamp fingerprint, cell line, drug, and
model digest when available.
"""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

_CACHE_ROOT = Path(__file__).resolve().parent / "logs" / "traj_cache"


def cache_dir_for_batch(batch_id: str) -> Path:
    return _CACHE_ROOT / batch_id


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sim_params_suffix(
    *,
    phase_steps: int,
    n_walkers: int,
    update_scheme: str,
    set_update_prob: float,
) -> str:
    prob = str(set_update_prob).replace(".", "p")
    return f"p{int(phase_steps)}_w{int(n_walkers)}_{update_scheme}_u{prob}"


def cache_stem(
    model_stem: str,
    tag: str,
    *,
    phase_steps: int,
    n_walkers: int,
    update_scheme: str,
    set_update_prob: float,
) -> str:
    """Stable cache key: ``{tag}_{model}_{sim_params}``."""
    suffix = sim_params_suffix(
        phase_steps=phase_steps,
        n_walkers=n_walkers,
        update_scheme=update_scheme,
        set_update_prob=set_update_prob,
    )
    return f"{tag}_{model_stem}_{suffix}"


def cache_paths(
    cache_dir: Path,
    model_stem: str,
    tag: str,
    *,
    phase_steps: int,
    n_walkers: int,
    update_scheme: str,
    set_update_prob: float,
) -> tuple[Path, Path]:
    stem = cache_stem(
        model_stem,
        tag,
        phase_steps=phase_steps,
        n_walkers=n_walkers,
        update_scheme=update_scheme,
        set_update_prob=set_update_prob,
    )
    return cache_dir / f"{stem}.npz", cache_dir / f"{stem}_all_nodes.csv"


def npz_scalar(value: Any) -> Any:
    """Convert 0-d numpy scalars / 1-element arrays to Python scalars."""
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return value.item()
        if value.size == 1:
            return value.reshape(()).item()
    return value


def load_traj_cache(
    npz_path: Path,
) -> tuple[np.ndarray, list[str], dict[str, Any]] | None:
    """Load a trajectory cache file, or ``None`` if missing/unreadable."""
    if not npz_path.is_file():
        return None
    try:
        with np.load(npz_path, allow_pickle=False) as data:
            traj = np.asarray(data["traj"], dtype=np.float64)
            varnames = [
                str(npz_scalar(x)) for x in np.asarray(data["varnames"]).tolist()
            ]
            keys = set(data.files)
            meta = {
                "phase_steps": int(npz_scalar(data["phase_steps"])),
                "n_walkers": int(npz_scalar(data["n_walkers"])),
                "update_scheme": str(npz_scalar(data["update_scheme"])),
                "set_update_prob": float(npz_scalar(data["set_update_prob"])),
                "cell_line": str(npz_scalar(data["cell_line"])),
                "drug": str(npz_scalar(data["drug"])),
                "model": str(npz_scalar(data["model"])),
                "tag": str(npz_scalar(data["tag"])) if "tag" in keys else "",
                "fingerprint": (
                    str(npz_scalar(data["fingerprint"]))
                    if "fingerprint" in keys
                    else ""
                ),
                "model_digest": (
                    str(npz_scalar(data["model_digest"]))
                    if "model_digest" in keys
                    else ""
                ),
            }
    except Exception as exc:  # noqa: BLE001
        print(f"  traj cache unreadable ({npz_path.name}): {exc}")
        return None
    if traj.ndim != 2 or traj.shape[1] != len(varnames):
        print(f"  traj cache shape mismatch, ignoring {npz_path.name}")
        return None
    return traj, varnames, meta


def save_traj_cache(
    npz_path: Path,
    csv_path: Path,
    *,
    traj: np.ndarray,
    varnames: Sequence[str],
    model_stem: str,
    tag: str,
    cell_line: str,
    drug: str,
    fingerprint: str,
    phase_steps: int,
    n_walkers: int,
    update_scheme: str,
    set_update_prob: float,
    drug_onset: int,
    model_digest: str = "",
) -> None:
    """Persist full walker-mean activity for every node vs time."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "traj": np.asarray(traj, dtype=np.float64),
        "varnames": np.asarray(list(varnames), dtype=str),
        "phase_steps": np.int64(phase_steps),
        "n_walkers": np.int64(n_walkers),
        "update_scheme": np.asarray(update_scheme),
        "set_update_prob": np.float64(set_update_prob),
        "cell_line": np.asarray(cell_line),
        "drug": np.asarray(drug),
        "model": np.asarray(model_stem),
        "tag": np.asarray(tag),
        "fingerprint": np.asarray(fingerprint),
        "drug_onset": np.int64(drug_onset),
    }
    if model_digest:
        payload["model_digest"] = np.asarray(model_digest)
    np.savez_compressed(npz_path, **payload)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "drug_on", *varnames])
        for t in range(traj.shape[0]):
            writer.writerow(
                [
                    t,
                    int(t >= drug_onset),
                    *[float(traj[t, i]) for i in range(traj.shape[1])],
                ]
            )


def meta_matches(
    meta: Mapping[str, Any],
    *,
    tag: str,
    cell_line: str,
    drug: str,
    phase_steps: int,
    n_walkers: int,
    update_scheme: str,
    set_update_prob: float,
    fingerprint: str,
    accepted_tags: Sequence[str] = (),
    model_digest: str = "",
) -> bool:
    if (
        int(meta.get("phase_steps", -1)) != int(phase_steps)
        or int(meta.get("n_walkers", -1)) != int(n_walkers)
        or str(meta.get("update_scheme", "")) != update_scheme
        or float(meta.get("set_update_prob", -1.0)) != float(set_update_prob)
    ):
        return False
    meta_cell = str(meta.get("cell_line", "") or "")
    if meta_cell and meta_cell != cell_line:
        return False
    cached_digest = str(meta.get("model_digest", "") or "")
    if cached_digest and model_digest and cached_digest != model_digest:
        return False
    meta_tag = str(meta.get("tag", "") or "")
    allowed = {tag, *accepted_tags}
    if meta_tag:
        if meta_tag == tag and str(meta.get("fingerprint", "")) == fingerprint:
            return True
        return meta_tag in allowed and str(meta.get("fingerprint", "")) == fingerprint
    meta_drug = str(meta.get("drug", "") or "")
    return (
        str(meta.get("cell_line", "")) == cell_line
        and meta_drug in {drug, f"{drug}=1"}
        and tag in allowed
    )
