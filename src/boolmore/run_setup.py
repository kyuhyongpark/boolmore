"""Config → Evaluator / GAConfig wiring shared by ``run_ga`` and eval scripts."""

from collections.abc import Sequence
from functools import partial
from pathlib import Path

from boolmore.batch_summary import best_model_paths_from_batch
from boolmore.evaluation.agreement import (
    build_related_nodes,
    flatten_related_nodes,
)
from boolmore.evaluation.score import Evaluator
from boolmore.evaluation.nav_score import get_NAV_scores
from boolmore.evaluation.phenotype_score import get_phenotype_scores
from boolmore.genetic.algorithm import GAConfig
from boolmore.inference.prediction import (
    NAV_METHODS,
    get_NAV_prediction,
    get_phenotype_prediction,
)
from boolmore.io.load import import_NAV_exps, import_phenotypes, load_json_config, load_model
from boolmore.io.nav import (
    cross_group_comparative_ids,
    experiment_group_by_id,
    experiment_ids_where,
    experiment_provenance_by_id,
    ids_with_partners_in_subset,
    reweight_by_provenance_triples,
)
from boolmore.io.paths import project_root
from boolmore.outcome import ComparativeOutcome


def start_top_n_from_config(config: dict) -> int:
    """Return ``start_top_n``, defaulting to ``parameters.keep``."""
    params = config.get("parameters") or {}
    if "start_top_n" in config and config["start_top_n"] is not None:
        top_n = int(config["start_top_n"])
    elif "start_top_n" in params and params["start_top_n"] is not None:
        top_n = int(params["start_top_n"])
    else:
        top_n = int(params.get("keep", 1))
    if top_n < 1:
        raise ValueError(f"start_top_n must be >= 1, got {top_n}")
    return top_n


def resolve_starts(config: dict) -> list[str]:
    """Normalize config start sources to a non-empty list of path strings.

    Accepts either ``start`` (string or list of strings) or
    ``start_from_batch`` (path to a prior batch directory). The two keys are
    mutually exclusive. ``start_top_n`` (default ``parameters.keep``) limits
    how many models are taken from a batch.
    """
    has_start = "start" in config and config["start"] is not None
    has_batch = "start_from_batch" in config and config["start_from_batch"]
    if has_start and has_batch:
        raise ValueError("config cannot set both 'start' and 'start_from_batch'")

    top_n = start_top_n_from_config(config)

    if has_batch:
        batch = Path(str(config["start_from_batch"]))
        if not batch.is_absolute():
            batch = project_root() / batch
        paths = best_model_paths_from_batch(batch, top_n)
        return [str(p) for p in paths]

    if not has_start:
        raise ValueError("config must set 'start' or 'start_from_batch'")

    raw = config["start"]
    if isinstance(raw, str):
        paths = [raw]
    elif isinstance(raw, (list, tuple)):
        paths = [str(p) for p in raw]
    else:
        raise TypeError(
            f"config['start'] must be a string or list of strings, got {type(raw)}"
        )
    paths = [p for p in paths if p]
    if not paths:
        raise ValueError("config['start'] must be a non-empty path or list of paths")
    return paths


def build_run_config(
    *,
    json_file: str | None = None,
    run_type: str | None = None,
    data_file: str | None = None,
    base_file: str | None = None,
    start_file: str | None = None,
    stop_if_max: bool | None = None,
    hierarchy: bool | None = None,
    nav_method: str | None = None,
) -> dict:
    """Build a run config dict from JSON or inline args."""
    if json_file is not None:
        if any(
            x is not None
            for x in [
                run_type,
                data_file,
                base_file,
                start_file,
                stop_if_max,
                hierarchy,
                nav_method,
            ]
        ):
            raise ValueError("If json file is given, other parameters should not be given.")

        path = Path(json_file)
        if not path.is_absolute():
            path = project_root() / path
        return load_json_config(path.resolve())

    if any(x is None for x in [run_type, data_file, base_file]):
        raise ValueError(
            "If json file is not given, run_type, data_file and base_file must be given."
        )

    return {
        "run_type": run_type,
        "data": data_file,
        "base": base_file,
        "start": start_file if start_file is not None else base_file,
        "hierarchy": hierarchy if hierarchy is not None else True,
        "nav_method": nav_method if nav_method is not None else "min_traps",
        "ldoi_prune": True,
        "default_sources": {},
        "generate_defaults": True,
        "constraints": {
            "fixed": [],
            "regulate": {},
            "necessary": {},
            "group": {},
            "possible_constant": [],
        },
        "edge_pool": [],
        "parameters": {
            "stop_if_max": stop_if_max if stop_if_max is not None else True,
            "starting_gen": 0,
            "total_iter": 10,
            "per_iter": 10,
            "keep": 2,
            "mix": 0,
            "prob": 0.1,
            "edge_prob": 0.5,
            "order_by": ["n_extra_edges", "n_prime_implicants"],
        },
    }


def _nav_column_kwargs(
    config: dict,
    *,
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
) -> dict:
    """Resolve NAV CSV column kwargs from config ``nav_columns`` and overrides.

    Explicit keyword arguments take precedence over ``config["nav_columns"]``.
    Keys in ``nav_columns`` are ``id``, ``weight``, ``observed``, ``outcome``,
    ``provenance``, ``fixes``, ``context``, ``intervention``, and
    ``fixes_allow_override``. Top-level ``config["weight_mode"]`` selects
    imported vs provenance-triple weights. Omitted keys fall through to
    ``import_NAV_exps`` defaults.
    """
    nav_cols = config.get("nav_columns") or {}
    if not isinstance(nav_cols, dict):
        raise ValueError("config['nav_columns'] must be a dict when present")

    resolved = {
        "id_col": id_col if id_col is not None else nav_cols.get("id"),
        "weight_col": weight_col if weight_col is not None else nav_cols.get("weight"),
        "observed_col": (
            observed_col if observed_col is not None else nav_cols.get("observed")
        ),
        "outcome_col": (
            outcome_col if outcome_col is not None else nav_cols.get("outcome")
        ),
        "provenance_col": (
            provenance_col
            if provenance_col is not None
            else nav_cols.get("provenance")
        ),
        "fixes_cols": fixes_cols if fixes_cols is not None else nav_cols.get("fixes"),
        "context_cols": (
            context_cols if context_cols is not None else nav_cols.get("context")
        ),
        "intervention_cols": (
            intervention_cols
            if intervention_cols is not None
            else nav_cols.get("intervention")
        ),
        "fixes_allow_override": (
            fixes_allow_override
            if fixes_allow_override is not None
            else nav_cols.get("fixes_allow_override")
        ),
        "weight_mode": (
            weight_mode if weight_mode is not None else config.get("weight_mode")
        ),
    }
    return {key: value for key, value in resolved.items() if value is not None}


def build_evaluator(
    config: dict | str | Path,
    *,
    verbose: bool = False,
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
) -> Evaluator:
    """Build a ready ``Evaluator`` from a config dict or JSON path.

    Optional column kwargs override ``config["nav_columns"]`` when set.
    ``nav_columns`` keys are ``id``, ``weight``, ``observed``, ``outcome``,
    ``provenance``, ``fixes``, ``context``, ``intervention``, and
    ``fixes_allow_override``. Top-level ``weight_mode`` selects imported vs
    provenance-triple weights. If neither is set, ``import_NAV_exps``
    defaults apply.
    """
    if not isinstance(config, dict):
        path = Path(config)
        if not path.is_absolute():
            path = project_root() / path
        config = load_json_config(path.resolve())

    run_type = config["run_type"]
    data_path = (project_root() / config["data"]).resolve()
    base_path = (project_root() / config["base"]).resolve()
    hierarchy = config["hierarchy"]
    nav_method = config.get("nav_method", "min_traps")
    if nav_method not in NAV_METHODS:
        raise ValueError(
            f"Unknown nav_method {nav_method!r}; expected one of {NAV_METHODS}"
        )
    ldoi_prune = config.get("ldoi_prune", True)
    default_sources = dict(config["default_sources"])
    generate_defaults = config["generate_defaults"]
    constraints = config["constraints"]
    edge_pool = config["edge_pool"]

    if verbose:
        print(f"Loading base model from {base_path}")
    base_model = load_model(base_path, edge_pool=edge_pool)
    if verbose:
        print("Base model loaded.")

    if verbose:
        print(f"Loading experimental data from {data_path}")
    if run_type == "NAV":
        if generate_defaults:
            for node, primes in base_model.primes.items():
                if primes == [[{node: 0}], [{node: 1}]]:
                    default_sources[node] = 0

        nav_kwargs = _nav_column_kwargs(
            config,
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

        exps = import_NAV_exps(
            str(data_path),
            node_names=list(base_model.primes),
            **nav_kwargs,
        )
        related_nodes = build_related_nodes(base_model.primes, exps)
        nav_nodes = flatten_related_nodes(related_nodes)
        prediction_fn = partial(
            get_NAV_prediction, method=nav_method, nodes=nav_nodes
        )
        score_fn = partial(
            get_NAV_scores,
            default_sources=default_sources,
            hierarchy=hierarchy,
            related_nodes=related_nodes,
            validate_co_located=False,
        )
    elif run_type == "Phenotype":
        exps = import_phenotypes(str(data_path))
        prediction_fn = get_phenotype_prediction
        score_fn = get_phenotype_scores
        nav_nodes = None
    else:
        raise ValueError(f"Unsupported run type: {run_type}")

    if verbose:
        print("Experimental data loaded.")
        print(f"experiments: {len(exps)}")
        print(f"total weight: {sum(exp.weight for exp in exps)}")
        if run_type == "NAV":
            print(f"distinct interventions: {len({exp.fixes for exp in exps})}")
            outcomes: dict[str, int] = {}
            n_comparative = 0
            for exp in exps:
                if isinstance(exp.outcome, ComparativeOutcome):
                    n_comparative += 1
                else:
                    key = str(exp.outcome)
                    outcomes[key] = outcomes.get(key, 0) + 1
            print(f"outcomes: {outcomes}")
            print(f"comparative outcomes: {n_comparative}")
        print()

    evaluator = Evaluator(
        base=base_model,
        experiments=exps,
        prediction_fn=prediction_fn,
        score_fn=score_fn,
        constraints=constraints,
        run_type=run_type,
        hierarchy=hierarchy,
        nav_method=nav_method,
        ldoi_prune=ldoi_prune,
        default_sources=default_sources,
        generate_defaults=generate_defaults,
        nav_nodes=nav_nodes,
    )

    mo = config.get("multi_objective")
    if mo:
        if run_type != "NAV":
            raise ValueError("multi_objective requires run_type 'NAV'")
        if not isinstance(mo, dict):
            raise ValueError("config['multi_objective'] must be a dict")
        column = mo.get("column")
        value = mo.get("value")
        if column is None or value is None:
            raise ValueError(
                "config['multi_objective'] must set 'column' and 'value'"
            )
        id_col = nav_kwargs.get("id_col", "id")
        partial_evaluator = build_partial_evaluator(
            evaluator,
            data_path,
            column=str(column),
            value=str(value),
            id_col=id_col,
        )
        evaluator.partial_evaluator = partial_evaluator
        if verbose:
            print(
                f"multi_objective: {column}={value!r} "
                f"({len(partial_evaluator.experiments)} experiments, "
                f"weight {sum(e.weight for e in partial_evaluator.experiments)})"
            )
            print()

    return evaluator


def build_partial_evaluator(
    evaluator: Evaluator,
    data_path: Path | str,
    *,
    column: str,
    value: str,
    id_col: str | Sequence[str] = "id",
) -> Evaluator:
    """Build a cell-line (or group) evaluator: filter, drop cross-group, reweight.

    Mirrors ``analysis/models/score_cell_line_vs_whole.py``: keep experiments whose
    ``column`` equals ``value``, drop dangling/cross-group comparatives, then
    recompute provenance-triple weights on the remainder.
    """
    path = Path(data_path)
    candidate_ids = experiment_ids_where(path, column, value, id_col=id_col)
    if not candidate_ids:
        raise ValueError(f"No experiments with {column}={value!r} in {path}")

    id_to_group = experiment_group_by_id(path, column, id_col=id_col)
    provenance_by_id = experiment_provenance_by_id(path, id_col=id_col)
    cross = cross_group_comparative_ids(evaluator.experiments, id_to_group)
    keep = ids_with_partners_in_subset(evaluator.experiments, candidate_ids)
    keep = [exp_id for exp_id in keep if exp_id not in cross]
    if not keep:
        raise ValueError(
            f"No usable experiments for {column}={value!r} after dropping "
            f"cross-group / dangling comparatives"
        )

    keep_set = set(keep)
    exps = [exp for exp in evaluator.experiments if exp.id in keep_set]
    provenances = [provenance_by_id[exp.id] for exp in exps]
    reweighted = reweight_by_provenance_triples(exps, provenances)
    return evaluator.with_experiments(reweighted)


def build_ga_config(
    config: dict,
    *,
    seed: int | None = None,
    core: int = 1,
) -> GAConfig:
    """Build ``GAConfig`` from the ``parameters`` section of a run config."""
    parameters = dict(config["parameters"])
    multi_objective = bool(config.get("multi_objective"))
    return GAConfig(
        **parameters,
        seed=seed,
        core=core,
        multi_objective=multi_objective,
    )

