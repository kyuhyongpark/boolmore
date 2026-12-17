"""GA orchestration: config bootstrap, logging, and model export."""

from __future__ import annotations

import csv
import datetime
import json
import os
import pickle
import shutil
import sys
from collections.abc import Sequence
from datetime import timezone
from pathlib import Path
from typing import TextIO

from boolmore.boolean_functions import prime2bnet
from boolmore.evaluation.metrics import compare_model_functions
from boolmore.io.export import export_candidate
from boolmore.io.paths import project_root
from boolmore.evaluation.score import Evaluator
from boolmore.genetic.algorithm import GAOutcome, GAState, ga_main
from boolmore.genetic.pareto import first_front, pareto_rank_map, select_pareto_survivors, sort_population_mo
from boolmore.genetic.population import Candidate, sort_population
from boolmore.genetic.operators.reproduction import Reproducer
from boolmore.genetic.selection import Selector
from boolmore.io.load import import_NAV_exps, load_model, load_primes
from boolmore.model import Model
from boolmore.run_setup import (
    _nav_column_kwargs,
    build_evaluator,
    build_ga_config,
    build_run_config,
    resolve_starts,
    start_top_n_from_config,
)
from boolmore.batch_summary import write_batch_summary_csv
from boolmore.runtime_info import (
    SCHEMA_VERSION as RUN_META_SCHEMA_VERSION,
    collect_environment,
    collect_git_info,
    format_meta_oneline,
    write_json,
)

_EVAL_CSV_FIELDS = (
    "iteration",
    "id",
    "generation",
    "score",
    "max_score",
    "partial_score",
    "partial_max_score",
    "pareto_rank",
    "is_upper_bound",
    "n_prime_implicants",
    "n_eff_edges",
    "n_eff_self_edges",
    "n_extra_edges",
    "satisfies_constraints",
)


class RunLogger:
    """Mirror every stdout write to a log file."""

    def __init__(self, path: str):
        self.path = path
        self._fp: TextIO = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout
        sys.stdout = self  # type: ignore[assignment]

    def write(self, data: str) -> int:
        self._stdout.write(data)
        self._fp.write(data)
        self._fp.flush()
        return len(data)

    def flush(self) -> None:
        self._stdout.flush()
        self._fp.flush()

    def isatty(self) -> bool:
        return self._stdout.isatty()

    def close(self) -> None:
        if sys.stdout is self:
            sys.stdout = self._stdout
        self._fp.close()


def log_candidate(candidate: Candidate, label: str, path: str) -> None:
    """Print candidate path, eval/model summary, and bnet rules."""
    print(f"\n{label}: {os.path.abspath(path)}")
    print(candidate.info())
    print("targets,\tfactors")
    print(candidate.model.bnet)


def _rule_rhs(node: str, primes) -> str:
    """Boolean rule body for ``node`` (without the ``node,\\t`` prefix)."""
    line = prime2bnet(node, primes)
    _, _, rhs = line.partition(",\t")
    return rhs if rhs else line


def _print_function_block(node: str, rows: list[tuple[str, str]]) -> None:
    """Print one node's compared rules with aligned labels."""
    print(f"\n  {node}")
    width = max(len(label) for label, _ in rows) + 1  # include ':'
    for label, text in rows:
        print(f"    {(label + ':'):<{width}} {text}")


def init_eval_csv(path: str) -> None:
    """Create/overwrite the per-model eval CSV with a header row."""
    with open(path, "w", newline="", encoding="utf-8") as fp:
        csv.DictWriter(fp, fieldnames=_EVAL_CSV_FIELDS).writeheader()


def append_generation_evals(
    path: str,
    state: GAState,
    *,
    order_by: list[str] | None = None,
    multi_objective: bool = False,
) -> None:
    """Append one summary row per model in ``state.population`` (no item_scores)."""
    ranks: dict[int, int] = {}
    if multi_objective and state.population:
        try:
            ranks = pareto_rank_map(state.population, order_by or [])
        except ValueError:
            ranks = {}
    rows = []
    for candidate in state.population:
        result = candidate.eval_result
        if result is None:
            continue
        rows.append({
            "iteration": state.iteration,
            "id": candidate.id,
            "generation": candidate.generation,
            "score": result.score,
            "max_score": result.max_score,
            "partial_score": result.partial_score,
            "partial_max_score": result.partial_max_score,
            "pareto_rank": ranks.get(candidate.id, ""),
            "is_upper_bound": result.is_upper_bound,
            "n_prime_implicants": result.n_prime_implicants,
            "n_eff_edges": result.n_eff_edges,
            "n_eff_self_edges": result.n_eff_self_edges,
            "n_extra_edges": result.n_extra_edges,
            "satisfies_constraints": result.satisfies_constraints,
        })
    if not rows:
        return
    with open(path, "a", newline="", encoding="utf-8") as fp:
        csv.DictWriter(fp, fieldnames=_EVAL_CSV_FIELDS).writerows(rows)


def export_generation_top(
    state: GAState,
    run_name: str,
    evaluator: Evaluator,
    export_top: int,
    export_thresh: float = 0.0,
) -> None:
    """Export top-N models from the current generation when above threshold."""
    if not export_top:
        return
    for candidate in state.population[:export_top]:
        result = candidate.eval_result
        if result is not None and result.score > export_thresh:
            export_candidate(candidate, run_name, evaluator=evaluator)


def export_models(
        final_state: GAState,
        run_name: str,
        evaluator: Evaluator,
        export_same: bool = False,
        *,
        multi_objective: bool = False,
        order_by: list[str] | None = None,
        ):
    """Export the final best model (and optional ties / Pareto front).

    When ``export_same`` and ``multi_objective``, export the entire first
    Pareto front. Otherwise export models with the same whole ``score``.
    """
    final = final_state.population[0]

    # Always export the final best model
    export_candidate(final, run_name, evaluator=evaluator)

    if not export_same:
        return

    if multi_objective:
        for candidate in first_front(final_state.population, order_by or []):
            if candidate is not final:
                export_candidate(candidate, run_name, evaluator=evaluator)
        return

    # Export all models tied with the best model in the final generation
    for candidate in final_state.population:
        if (
            candidate is not final
            and candidate.eval_result is not None
            and final.eval_result is not None
            and candidate.eval_result.score == final.eval_result.score
        ):
            export_candidate(candidate, run_name, evaluator=evaluator)


def _utc_now() -> datetime.datetime:
    return datetime.datetime.now(timezone.utc)


def _utc_stamp() -> str:
    return _utc_now().strftime("%Y%m%dT%H%M%SZ")


def _resolve_under_root(path: str | Path) -> Path:
    """Resolve ``path`` under ``project_root()`` unless it is already absolute."""
    p = Path(path)
    if p.is_absolute():
        return p.resolve()
    return (project_root() / p).resolve()


def _last_iter_line(seed_log: str | Path) -> str | None:
    """Return the last GA progress line (``iter N/M | …``) from a seed log."""
    last = None
    with open(seed_log, encoding="utf-8") as fp:
        for line in fp:
            if line.startswith("iter "):
                last = line.rstrip("\n")
    return last


def _path_for_config(path: Path) -> str:
    """Prefer a project-root-relative POSIX path for JSON config fields."""
    try:
        return path.resolve().relative_to(project_root()).as_posix()
    except ValueError:
        return str(path.resolve())


def _write_model_snapshot(src: Path, stem: Path) -> Path:
    """Write ``{stem}.bnet`` and ``{stem}.pkl`` from ``src``; return the ``.pkl`` path.

    The pickle is what subsequent loads use (faster for large models). The
    ``.bnet`` remains as a human-readable companion in the batch folder.
    """
    primes = load_primes(src)
    model = Model.from_primes(primes)
    bnet_path = stem.with_suffix(".bnet")
    pkl_path = stem.with_suffix(".pkl")
    with open(bnet_path, "w", encoding="utf-8") as fp:
        fp.write("targets,\tfactors\n")
        fp.write(model.bnet)
        if not model.bnet.endswith("\n"):
            fp.write("\n")
    with open(pkl_path, "wb") as fp:
        pickle.dump(primes, fp)
    return pkl_path


def _write_data_csv(src: Path, dest: Path) -> None:
    """Copy ``src`` to ``dest`` as CSV (re-delimiter if the source is TSV)."""
    if src.suffix.lower() == ".csv":
        shutil.copy2(src, dest)
        return
    delimiter = "\t" if src.suffix.lower() == ".tsv" else ","
    with open(src, encoding="utf-8", newline="") as inp, open(
        dest, "w", encoding="utf-8", newline=""
    ) as out:
        reader = csv.reader(inp, delimiter=delimiter)
        writer = csv.writer(out)
        writer.writerows(reader)


def _absolute_model_path(path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = project_root() / p
    return p.resolve()


def _snapshot_batch_assets(
    batch_dir: Path, config_dict: dict
) -> dict[str, Path | list[Path]]:
    """Store fixed-name snapshots in ``batch_dir``: ``data.csv``, ``base.*``, starts.

    Single start → ``start.bnet`` / ``start.pkl``. Multiple starts →
    ``starts/00.pkl``, ``starts/01.pkl``, … (plus matching ``.bnet`` files).

    NAV data is materialized in preprocessed CSV form (via ``import_NAV_exps``).
    Phenotype data is copied/converted to ``data.csv``. Models are written as
    both ``.bnet`` and ``.pkl``; the returned paths point at the ``.pkl`` files
    for ``config.json`` (faster loads for large models).
    """
    data_src = _absolute_model_path(config_dict["data"])
    base_src = _absolute_model_path(config_dict["base"])
    start_srcs = [_absolute_model_path(p) for p in resolve_starts(config_dict)]

    base_dest = _write_model_snapshot(base_src, batch_dir / "base")
    if len(start_srcs) == 1:
        start_dests = [_write_model_snapshot(start_srcs[0], batch_dir / "start")]
    else:
        starts_dir = batch_dir / "starts"
        starts_dir.mkdir(parents=True, exist_ok=True)
        start_dests = [
            _write_model_snapshot(src, starts_dir / f"{i:02d}")
            for i, src in enumerate(start_srcs)
        ]

    data_dest = batch_dir / "data.csv"
    if config_dict["run_type"] == "NAV":
        staging = batch_dir / f"_data_src{data_src.suffix}"
        shutil.copy2(data_src, staging)
        # Pass base primes so comparative Outcome range uses 1/(2k).
        node_names = list(load_primes(base_src))
        import_NAV_exps(
            str(staging),
            node_names=node_names,
            write_preprocessed=True,
            **_nav_column_kwargs(config_dict),
        )
        preprocessed = staging.with_name(f"{staging.stem}_preprocessed.csv")
        if preprocessed.exists():
            preprocessed.replace(data_dest)
        else:
            _write_data_csv(staging, data_dest)
        staging.unlink(missing_ok=True)
        preprocessed.unlink(missing_ok=True)
    else:
        _write_data_csv(data_src, data_dest)

    return {"data": data_dest, "base": base_dest, "starts": start_dests}


def run_batch(
    config: str | Path,
    *,
    seeds: Sequence[int],
    core: int = 1,
    run_name: str | None = None,
    runs_root: str | Path = "runs",
    config_overrides: dict | None = None,
    parameter_overrides: dict | None = None,
    export_top: int = 0,
    export_thresh: float = 0.0,
    export_same: bool = False,
) -> Path:
    """Run GA for one or more seeds under ``{runs_root}/{batch_name}/``.

    Creates a batch folder with ``config.json``, ``run_meta.json`` (git +
    environment provenance), ``summary.csv`` (per-seed bests), ``batch.log``,
    fixed-name snapshots (``data.csv``, ``base.bnet``/``.pkl``, and either
    ``start.bnet``/``.pkl`` or ``starts/NN.*``; config points at the ``.pkl``
    paths), and per-seed subdirectories ``seed_NNN/``. Named ``run_name``
    folders are overwritten; ``run_name=None`` uses a UTC stamp folder.

    Parameters
    ----------
    config :
        Path to the study JSON (relative to project root, or absolute).
    seeds :
        Random seeds to run (one folder each). A single-element sequence is a
        single-seed batch with the same layout.
    core :
        Parallel evaluation cores forwarded to each ``run_ga`` call.
    run_name :
        Batch folder name, or ``None`` for a UTC stamp.
    runs_root :
        Parent directory for batch folders (relative to project root, or absolute).
    config_overrides, parameter_overrides :
        Optional dicts applied on top of the source JSON / its ``parameters``.
    export_top, export_thresh, export_same :
        Forwarded to each ``run_ga`` call.

    Returns
    -------
    Path
        Absolute path to the batch directory.
    """
    source_config = _resolve_under_root(config)
    runs_root_path = _resolve_under_root(runs_root)
    runs_root_path.mkdir(parents=True, exist_ok=True)

    overrides = dict(config_overrides or {})
    param_overrides = dict(parameter_overrides or {})

    named = run_name is not None
    batch_name = run_name if named else _utc_stamp()
    batch_dir = runs_root_path / batch_name

    if named:
        if batch_dir.exists():
            shutil.rmtree(batch_dir)
        batch_dir.mkdir(parents=True)
    else:
        batch_dir.mkdir(parents=True, exist_ok=False)

    with open(source_config, encoding="utf-8") as fp:
        config_dict = json.load(fp)
    config_dict.update(overrides)
    if param_overrides:
        config_dict.setdefault("parameters", {}).update(param_overrides)

    start_from_batch = config_dict.get("start_from_batch")
    snapshots = _snapshot_batch_assets(batch_dir, config_dict)
    config_dict["data"] = _path_for_config(snapshots["data"])
    config_dict["base"] = _path_for_config(snapshots["base"])
    start_cfgs = [_path_for_config(p) for p in snapshots["starts"]]
    config_dict["start"] = start_cfgs[0] if len(start_cfgs) == 1 else start_cfgs
    config_dict.pop("start_from_batch", None)

    config_path = batch_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as fp:
        json.dump(config_dict, fp, indent=2)
        fp.write("\n")

    root = project_root()
    started_batch = _utc_now()
    git = collect_git_info(root)
    environment = collect_environment()
    meta_path = batch_dir / "run_meta.json"
    run_meta: dict = {
        "schema_version": RUN_META_SCHEMA_VERSION,
        "started_utc": started_batch.isoformat(),
        "finished_utc": None,
        "source_config": str(source_config),
        "config_overrides": overrides,
        "parameter_overrides": param_overrides,
        "seeds": list(seeds),
        "core": core,
        "git": git,
        "environment": environment,
    }
    write_json(meta_path, run_meta)

    batch_log = batch_dir / "batch.log"
    summaries: list[tuple[int, str, str]] = []

    try:
        with open(batch_log, "w", encoding="utf-8") as log:
            start_paths = snapshots["starts"]
            log.write(f"batch_dir={batch_dir}\n")
            log.write(f"source_config={source_config}\n")
            log.write(f"data={snapshots['data']}\n")
            log.write(f"base={snapshots['base']}\n")
            log.write(f"n_starts={len(start_paths)}\n")
            if start_from_batch:
                log.write(f"start_from_batch={start_from_batch}\n")
            for i, path in enumerate(start_paths):
                log.write(f"start[{i}]={path}\n")
            log.write(f"config_overrides={overrides}\n")
            log.write(f"parameter_overrides={param_overrides}\n")
            log.write(f"seeds={list(seeds)}\n")
            log.write(f"core={core}\n")
            log.write(f"{format_meta_oneline(git=git, environment=environment)}\n\n")
            log.flush()

            for seed in seeds:
                seed_dir = batch_dir / f"seed_{seed:03d}"
                seed_dir.mkdir()
                run_prefix = seed_dir / f"seed_{seed:03d}"
                seed_log_path = f"{run_prefix}_log.txt"

                started = _utc_now()
                log.write(f"[{started.isoformat()}] start seed={seed} dir={seed_dir}\n")
                log.flush()
                print(f"\n=== seed={seed} → {seed_dir} ===\n")

                run_ga(
                    json_file=str(config_path),
                    run_name=str(run_prefix),
                    seed=seed,
                    core=core,
                    export_top=export_top,
                    export_thresh=export_thresh,
                    export_same=export_same,
                    write_run_meta=False,
                )

                finished = _utc_now()
                elapsed = finished - started
                iter_line = _last_iter_line(seed_log_path) or "(no iter line found)"
                summaries.append((seed, str(elapsed), iter_line))

                log.write(
                    f"[{finished.isoformat()}] done  seed={seed} "
                    f"elapsed={elapsed}\n"
                )
                log.write(f"  {iter_line}\n")
                log.flush()

            log.write("\n--- summary ---\n")
            for seed, elapsed, iter_line in summaries:
                log.write(f"seed={seed}  elapsed={elapsed}\n")
                log.write(f"  {iter_line}\n")
            log.flush()
    finally:
        run_meta["finished_utc"] = _utc_now().isoformat()
        write_json(meta_path, run_meta)

    summary_csv = write_batch_summary_csv(batch_dir)
    if summary_csv is not None:
        print(f"Wrote {summary_csv}")
    print(f"\nAll runs finished. Outputs in {batch_dir}")
    return batch_dir


def run_ga(
        json_file:str|None=None,
        run_type:str|None=None,
        data_file:str|None=None,
        base_file:str|None=None,
        start_file:str|None=None,
        stop_if_max:bool|None=None,
        hierarchy:bool|None=None,
        nav_method:str|None=None,
        seed:int|None=None,
        run_name:str|None=None,
        export_top:int=0,
        export_thresh:float=0.0,
        export_same:bool=False,
        core:int=1,
        id_col: str | Sequence[str] | None = None,
        weight_col: str | Sequence[str] | None = None,
        observed_col: str | Sequence[str] | None = None,
        outcome_col: str | Sequence[str] | None = None,
        provenance_col: str | Sequence[str] | None = None,
        fixes_cols: Sequence[str] | None = None,
        context_cols: Sequence[str] | None = None,
        intervention_cols: Sequence[str] | None = None,
        fixes_allow_override: bool | None = None,
        weight_mode: str | None = None,
        write_run_meta: bool = True,
        )-> tuple[Candidate, Candidate, GAOutcome]:
    """
    Imports parameters, experiments, base model in the json file.
    Runs genetic algorithm and exports refined models.
    
    Instead of json file, locations of the data and base model can be used.
    In this case, constraints or extra edges are inapplicable.

    Parameters
    ----------
    json_file : str | None
        location of the json file containing parameters
    
    Optional
    --------
    run_type : str | None
        "Phenotype" or "NAV"
    data_file : str | None
        location of the data file that overrides the json file.
        Must be given if json_file is not given.
    base_file : str | None
        location of the base file that overrides the json file.
        Must be given if json_file is not given.
    start_file : str | None
        location of the bnet/pkl file of the starting model when not using
        a JSON config. If None with inline args, base is the start. JSON
        configs may instead use ``start`` (path or list) or
        ``start_from_batch``.
    stop_if_max : bool
        if True, stop when the max score is reached
    hierarchy : bool
        if True, hierarchy scoring is used
    nav_method : str | None
        NAV prediction method ("min_traps", "ldoi", or "ldoi_enhanced");
        default min_traps

    seed : int | None
        random seed for reproducibility
    run_name : str | None
        Prefix for all run outputs: ``(run_name)_log.txt``,
        ``(run_name)_evals.csv``, and exported ``.bnet`` / ``.pkl`` /
        ``_score.csv`` files. If None, defaults to
        ``{start_stem}_{YYYYMMDDTHHMMSSZ}`` (UTC) so successive runs do
        not overwrite each other. Pass an explicit name (e.g. ``"demo"``)
        to overwrite a fixed set of files.
    export_top : int
        export top models from each generation
    export_thresh : float
        export models with scores higher than this
    export_same : bool
        if True, export models with the same score for the final generation
    core : int
        if larger than 1, model evaluation is done in parallel
    id_col, weight_col, observed_col, outcome_col, provenance_col, fixes_cols,
    context_cols, intervention_cols, fixes_allow_override, weight_mode
        Optional NAV CSV column / merge / weight options that override
        ``nav_columns`` and top-level ``weight_mode`` in the JSON config.
        Leave as ``None`` to use the config block, or ``import_NAV_exps``
        defaults when the block is absent.
    write_run_meta : bool
        If True (default), write ``{run_name}_meta.json`` with git +
        environment provenance. ``run_batch`` sets this False and writes a
        single batch-level ``run_meta.json`` instead.

    Returns
    -------
    base : Candidate
        the base model and its evaluation
    starts : list[Candidate]
        evaluated starting model(s), before population padding
    outcome : GAOutcome
        final population plus compact per-iteration history

    """
    # ---------- Load run configuration ----------
    config_dict = build_run_config(
        json_file=json_file,
        run_type=run_type,
        data_file=data_file,
        base_file=base_file,
        start_file=start_file,
        stop_if_max=stop_if_max,
        hierarchy=hierarchy,
        nav_method=nav_method,
    )

    root = project_root()
    data_path = _absolute_model_path(config_dict["data"])
    base_path = _absolute_model_path(config_dict["base"])
    start_from_batch = config_dict.get("start_from_batch")
    start_paths = [_absolute_model_path(p) for p in resolve_starts(config_dict)]

    if run_name is None:
        stamp = datetime.datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        if len(start_paths) == 1:
            run_name = f"{start_paths[0].stem}_{stamp}"
        else:
            run_name = f"multi_start_{stamp}"

    LOG = run_name + "_log.txt"
    EVAL_CSV = run_name + "_evals.csv"
    META_JSON = run_name + "_meta.json"

    started_utc = _utc_now()
    git = collect_git_info(root) if write_run_meta else {}
    environment = collect_environment() if write_run_meta else {}
    run_meta: dict | None = None
    if write_run_meta:
        run_meta = {
            "schema_version": RUN_META_SCHEMA_VERSION,
            "started_utc": started_utc.isoformat(),
            "finished_utc": None,
            "wall_seconds": None,
            "seed": seed,
            "core": core,
            "run_name": run_name,
            "git": git,
            "environment": environment,
        }
        write_json(META_JSON, run_meta)

    logger = RunLogger(LOG)
    try:
        ga = build_ga_config(config_dict, seed=seed, core=core)
        init_eval_csv(EVAL_CSV)

        # ---------- General setup (before any loading) ----------
        print(f"RUN_TYPE={config_dict['run_type']!r}")
        print(f"DATA: {data_path}")
        print(f"BASE: {base_path}")
        if start_from_batch:
            print(f"START_FROM_BATCH: {start_from_batch}")
        print(f"N_STARTS={len(start_paths)}")
        for i, path in enumerate(start_paths):
            print(f"START[{i}]: {path}")
        print(f"HIERARCHY={config_dict['hierarchy']}")
        print(f"NAV_METHOD={config_dict.get('nav_method', 'min_traps')!r}")
        print(f"LDOI_PRUNE={config_dict.get('ldoi_prune', True)}")
        print(f"DEFAULT_SOURCES={config_dict.get('default_sources', {})}")
        print(f"GENERATE_DEFAULTS={config_dict.get('generate_defaults', True)}")
        print(f"CONSTRAINTS={config_dict.get('constraints')}")
        print(f"EDGE_POOL={config_dict.get('edge_pool')}")
        print()
        print(f"seed: {ga.seed}")
        print(f"stop if max: {ga.stop_if_max}")
        print(f"starting gen: {ga.starting_gen}")
        print(f"total iterations: {ga.total_iter}")
        print(f"per iteration: {ga.per_iter}")
        print(f"keep: {ga.keep}")
        print(f"mix: {ga.mix}")
        print(f"prob: {ga.prob}")
        print(f"edge prob: {ga.edge_prob}")
        print(f"order by: {ga.order_by}")
        print(f"multi_objective: {ga.multi_objective}")
        if ga.multi_objective:
            print(f"multi_objective config: {config_dict.get('multi_objective')}")
        print(f"{core=}")
        if write_run_meta:
            print(format_meta_oneline(git=git, environment=environment))
        print()

        # Loads base then experimental data (prints load messages + data stats)
        evaluator = build_evaluator(
            config_dict,
            verbose=True,
            id_col=id_col,
            weight_col=weight_col,
            observed_col=observed_col,
            outcome_col=outcome_col,
            provenance_col=provenance_col,
            fixes_cols=fixes_cols,
            context_cols=context_cols,
            intervention_cols=intervention_cols,
            fixes_allow_override=fixes_allow_override,
            weight_mode=weight_mode,
        )

        # ---------- Evaluate and print base (same detail as START/FINAL) ----------
        start_single = datetime.datetime.now()
        base_result = evaluator.evaluate(evaluator.base, detail=False)
        base = Candidate(model=evaluator.base, eval_result=base_result)
        end_single = datetime.datetime.now()
        log_candidate(base, "BASE", str(base_path))
        print(
            f"Elapsed time for single evaluation: {end_single-start_single}\n"
            f"Estimated GA evaluation time: "
            f"{(end_single-start_single)*ga.total_iter*ga.per_iter/core}\n"
        )

        # ---------- Load and evaluate starting model(s) ----------
        starts: list[Candidate] = []
        for i, start_path in enumerate(start_paths):
            if start_path == base_path:
                print(f"Starting model [{i}] is the base model.")
                start_model = evaluator.base
            else:
                print(f"Loading starting model [{i}] from {start_path}")
                start_model = load_model(start_path, base=evaluator.base)
                print(f"Starting model [{i}] loaded.")

            start_result = evaluator.evaluate(start_model, model_id=i, detail=False)
            cand = Candidate(start_model, i, ga.starting_gen, start_result)
            log_candidate(cand, "START", str(start_path))
            starts.append(cand)

        # Explicit path lists are truncated after eval; batch sources already
        # pre-filtered by summary score in resolve_starts.
        path_by_id = {c.id: p for c, p in zip(starts, start_paths)}
        if not start_from_batch:
            top_n = start_top_n_from_config(config_dict)
            if len(starts) > top_n:
                if ga.multi_objective:
                    starts = select_pareto_survivors(starts, top_n, ga.order_by)
                else:
                    starts = sort_population(starts, ga.order_by)[:top_n]
        kept_paths = [path_by_id[c.id] for c in starts]
        for i, cand in enumerate(starts):
            cand.id = i
        print()

        if ga.multi_objective:
            best_start = sort_population_mo(list(starts), ga.order_by)[0]
        else:
            best_start = sort_population(list(starts), ga.order_by)[0]
        best_start_path = kept_paths[best_start.id]

        # ---------- Run genetic algorithm ----------
        start_time = datetime.datetime.now()
        print(f"start_time: {start_time}\n")

        def on_generation(state: GAState) -> None:
            append_generation_evals(
                EVAL_CSV,
                state,
                order_by=ga.order_by,
                multi_objective=ga.multi_objective,
            )
            export_generation_top(
                state,
                run_name,
                evaluator,
                export_top=export_top,
                export_thresh=export_thresh,
            )

        selector = Selector(
            keep=ga.keep,
            order_by=ga.order_by,
            multi_objective=ga.multi_objective,
        )
        reproducer = Reproducer(
            selector=selector,
            constraints=evaluator.constraints,
            starting_id=len(starts),
        )
        outcome = ga_main(
            starts, evaluator, selector, reproducer, ga, on_generation=on_generation
        )
        print(f"Eval summaries: {os.path.abspath(EVAL_CSV)}")

        end_time = datetime.datetime.now()
        finished_utc = _utc_now()
        wall_seconds = (finished_utc - started_utc).total_seconds()
        if run_meta is not None:
            run_meta["finished_utc"] = finished_utc.isoformat()
            run_meta["wall_seconds"] = wall_seconds
            write_json(META_JSON, run_meta)

        print()
        export_models(
            outcome.final,
            run_name,
            evaluator,
            export_same=export_same,
            multi_objective=ga.multi_objective,
            order_by=ga.order_by,
        )

        final = outcome.final.population[0]
        log_candidate(
            final,
            "FINAL",
            f"{run_name}_{final.id}_gen{final.generation}.bnet",
        )

        # ---------- Analyze and report results ----------
        start_vs_final = compare_model_functions(best_start.model, final.model)

        print(
            f"Ran {len(outcome.history)} iterations, "
            f"generated {outcome.final.generated} models, "
            f"mutated {len(start_vs_final)} functions. "
            f"Elapsed: {end_time-start_time}"
        )
        print()

        print("-----modified functions-----")
        if len(starts) == 1 and best_start_path == base_path:
            for node, (start_prime, final_prime) in start_vs_final.items():
                _print_function_block(node, [
                    ("start", _rule_rhs(node, start_prime)),
                    ("final", _rule_rhs(node, final_prime)),
                ])
        else:
            base_vs_start = compare_model_functions(base.model, best_start.model)
            base_vs_final = compare_model_functions(base.model, final.model)
            differing_nodes = set(base_vs_start) | set(start_vs_final) | set(base_vs_final)
            for node in base.model.primes:
                if node not in differing_nodes:
                    continue
                if node not in base_vs_start:
                    start_text = "(same as base)"
                else:
                    start_text = _rule_rhs(node, best_start.model.primes[node])
                if node not in base_vs_final:
                    final_text = "(same as base)"
                elif node not in start_vs_final:
                    final_text = "(same as start)"
                else:
                    final_text = _rule_rhs(node, final.model.primes[node])
                _print_function_block(node, [
                    ("base", _rule_rhs(node, base.model.primes[node])),
                    ("start", start_text),
                    ("final", final_text),
                ])
            print(
                f"\n{len(differing_nodes)} out of {len(base.model.primes)} "
                f"functions differ among base, best start, and final"
            )

        return base, starts, outcome
    finally:
        logger.close()
