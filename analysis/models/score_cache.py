"""Shared NAV score cache for batch analysis scripts.

Caches whole-data and group-partial scores under
``analysis/models/logs/score_cache/<batch_run_id>/`` so later scripts can
reuse the same model scores.

Fingerprint inputs: ``data.csv``, ``config.json``, NAV method, and the
partial-scoring group column. Each entry is keyed by the scored model path
relative to the run directory and invalidated when that file's digest
changes.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCORE_CACHE_VERSION = 1
PARTIAL_SCHEME = "drop_cross_group_reweight_provenance_triple"
OVERWRITE_SCORES = os.environ.get("OVERWRITE_SCORES") == "1"

_CACHE_ROOT = Path(__file__).resolve().parent / "logs" / "score_cache"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cache_dir_for_batch(batch_id: str) -> Path:
    return _CACHE_ROOT / batch_id


def build_fingerprint(
    *,
    run_dir: Path,
    data_path: Path,
    config_path: Path,
    nav_method: str,
    group_column: str,
    run_type: str = "NAV",
) -> dict[str, Any]:
    return {
        "version": SCORE_CACHE_VERSION,
        "batch": run_dir.name,
        "data_sha256": file_sha256(data_path),
        "config_sha256": file_sha256(config_path),
        "run_type": run_type,
        "nav_method": nav_method,
        "group_column": group_column,
        "partial_scheme": PARTIAL_SCHEME,
    }


def model_relpath(model_path: Path, run_dir: Path) -> str:
    return model_path.resolve().relative_to(run_dir.resolve()).as_posix()


class ScoreCache:
    """Load, lookup, and persist whole / partial NAV scores for one batch."""

    def __init__(
        self,
        *,
        cache_dir: Path,
        fingerprint: dict[str, Any],
        run_dir: Path,
        overwrite: bool = False,
    ) -> None:
        self.cache_dir = cache_dir
        self.path = cache_dir / "scores.json"
        self.fingerprint = fingerprint
        self.run_dir = run_dir
        self.overwrite = overwrite
        self._models: dict[str, dict[str, Any]] = {}
        self.hits = 0
        self.misses = 0
        self._load()

    @classmethod
    def open(
        cls,
        *,
        run_dir: Path,
        data_path: Path,
        config_path: Path,
        nav_method: str,
        group_column: str,
        overwrite: bool | None = None,
    ) -> ScoreCache:
        fingerprint = build_fingerprint(
            run_dir=run_dir,
            data_path=data_path,
            config_path=config_path,
            nav_method=nav_method,
            group_column=group_column,
        )
        cache = cls(
            cache_dir=cache_dir_for_batch(run_dir.name),
            fingerprint=fingerprint,
            run_dir=run_dir,
            overwrite=OVERWRITE_SCORES if overwrite is None else overwrite,
        )
        return cache

    def _load(self) -> None:
        if self.overwrite:
            print(f"score cache: OVERWRITE_SCORES, ignoring {self.path}")
            return
        if not self.path.is_file():
            print(f"score cache: empty ({self.path})")
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"score cache unreadable ({exc}); starting fresh")
            return
        if not isinstance(raw, dict):
            print("score cache malformed; starting fresh")
            return
        if raw.get("fingerprint") != self.fingerprint:
            print("score cache fingerprint mismatch; starting fresh")
            return
        models = raw.get("models") or {}
        if not isinstance(models, dict):
            print("score cache models malformed; starting fresh")
            return
        self._models = {str(k): dict(v) for k, v in models.items() if isinstance(v, dict)}
        n_partial = sum(
            len(entry.get("partial") or {})
            for entry in self._models.values()
            if isinstance(entry.get("partial"), dict)
        )
        n_whole = sum(1 for entry in self._models.values() if entry.get("whole"))
        print(
            f"score cache: loaded {self.path}  "
            f"models={len(self._models)}  whole={n_whole}  partial={n_partial}"
        )

    def save(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "fingerprint": self.fingerprint,
            "updated_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
            "models": self._models,
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def _entry(self, model_path: Path) -> dict[str, Any] | None:
        rel = model_relpath(model_path, self.run_dir)
        entry = self._models.get(rel)
        if not isinstance(entry, dict):
            return None
        digest = file_sha256(model_path)
        if str(entry.get("digest", "")) != digest:
            return None
        return entry

    def _ensure_entry(
        self,
        model_path: Path,
        *,
        source: str = "",
        seed: int | None = None,
        n_nodes: int | None = None,
    ) -> dict[str, Any]:
        rel = model_relpath(model_path, self.run_dir)
        digest = file_sha256(model_path)
        entry = self._models.get(rel)
        if not isinstance(entry, dict) or str(entry.get("digest", "")) != digest:
            entry = {
                "digest": digest,
                "model": model_path.stem,
                "source": source,
                "seed": seed,
                "partial": {},
            }
            self._models[rel] = entry
        if source:
            entry["source"] = source
        if seed is not None or "seed" not in entry:
            entry["seed"] = seed
        if n_nodes is not None:
            entry["n_nodes"] = int(n_nodes)
        if not isinstance(entry.get("partial"), dict):
            entry["partial"] = {}
        return entry

    def lookup_whole(self, model_path: Path) -> dict[str, Any] | None:
        if self.overwrite:
            self.misses += 1
            return None
        entry = self._entry(model_path)
        whole = None if entry is None else entry.get("whole")
        if not isinstance(whole, dict):
            self.misses += 1
            return None
        try:
            hit = {
                "score": float(whole["score"]),
                "max_score": float(whole["max_score"]),
                "n_exps": int(whole["n_exps"]),
                "n_nodes": (
                    None if entry.get("n_nodes") is None else int(entry["n_nodes"])
                ),
            }
        except (KeyError, TypeError, ValueError):
            self.misses += 1
            return None
        self.hits += 1
        return hit

    def lookup_partial(self, model_path: Path, cell_line: str) -> dict[str, Any] | None:
        if self.overwrite:
            self.misses += 1
            return None
        entry = self._entry(model_path)
        partials = None if entry is None else entry.get("partial")
        row = None if not isinstance(partials, dict) else partials.get(cell_line)
        if not isinstance(row, dict):
            self.misses += 1
            return None
        try:
            hit = {
                "score": float(row["score"]),
                "max_score": float(row["max_score"]),
                "n_exps": int(row["n_exps"]),
                "n_nodes": (
                    None if entry.get("n_nodes") is None else int(entry["n_nodes"])
                ),
            }
        except (KeyError, TypeError, ValueError):
            self.misses += 1
            return None
        self.hits += 1
        return hit

    def store_whole(
        self,
        model_path: Path,
        *,
        score: float,
        max_score: float,
        n_exps: int,
        source: str = "",
        seed: int | None = None,
        n_nodes: int | None = None,
    ) -> None:
        entry = self._ensure_entry(
            model_path, source=source, seed=seed, n_nodes=n_nodes
        )
        entry["whole"] = {
            "score": float(score),
            "max_score": float(max_score),
            "n_exps": int(n_exps),
        }
        self.save()

    def store_partial(
        self,
        model_path: Path,
        cell_line: str,
        *,
        score: float,
        max_score: float,
        n_exps: int,
        source: str = "",
        seed: int | None = None,
        n_nodes: int | None = None,
    ) -> None:
        entry = self._ensure_entry(
            model_path, source=source, seed=seed, n_nodes=n_nodes
        )
        entry["partial"][cell_line] = {
            "score": float(score),
            "max_score": float(max_score),
            "n_exps": int(n_exps),
        }
        self.save()
