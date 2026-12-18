"""Shared helpers so Benchmarks scripts can call the current boolmore API."""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from pathlib import Path

from boolmore.evaluation.agreement import build_related_nodes, flatten_related_nodes
from boolmore.evaluation.nav_score import get_NAV_scores
from boolmore.evaluation.score import EvaluationResult, Evaluator
from boolmore.experiment import NAVExperiment
from boolmore.genetic.algorithm import GAConfig, ga_main
from boolmore.genetic.operators.reproduction import Reproducer
from boolmore.genetic.population import Candidate
from boolmore.genetic.selection import Selector
from boolmore.inference.prediction import get_NAV_prediction
from boolmore.io.load import import_NAV_exps, load_model
from boolmore.model import Model
from boolmore.types import ExpType

EMPTY_CONSTRAINTS = {
    "fixed": [],
    "regulate": {},
    "necessary": {},
    "group": {},
    "possible_constant": [],
}

DEFAULT_ORDER_BY = ["n_extra_edges", "n_prime_implicants"]


def default_sources_from_primes(primes: dict) -> dict[str, int]:
    """Treat every source node as 0, matching historical benchmark defaults."""
    sources: dict[str, int] = {}
    for node, node_primes in primes.items():
        if node_primes == [[{node: 0}], [{node: 1}]]:
            sources[node] = 0
    return sources


def load_base_model(path: str | Path, edge_pool: list | None = None) -> Model:
    return load_model(path, edge_pool=edge_pool)


def load_start_model(path: str | Path, base: Model) -> Model:
    return load_model(path, base=base)


def tuples_to_nav(experiments: Sequence[ExpType]) -> list[NAVExperiment]:
    """Convert benchmark ``ExpType`` tuples into ``NAVExperiment`` objects."""
    return [
        NAVExperiment(
            id=exp[0],
            weight=exp[1],
            fixes=exp[2],
            observed=exp[3],
            outcome=exp[4],
        )
        for exp in experiments
    ]


def load_nav_experiments(path: str | Path, base: Model) -> list[NAVExperiment]:
    return import_NAV_exps(path, node_names=list(base.primes))


def make_evaluator(
    base: Model,
    experiments: Sequence[NAVExperiment],
    *,
    constraints: dict | None = None,
    default_sources: dict[str, int] | None = None,
    generate_defaults: bool = False,
    hierarchy: bool = True,
    nav_method: str = "min_traps",
) -> Evaluator:
    if constraints is None:
        constraints = EMPTY_CONSTRAINTS
    sources = dict(default_sources) if default_sources is not None else {}
    if generate_defaults:
        sources.update(default_sources_from_primes(base.primes))

    related_nodes = build_related_nodes(base.primes, list(experiments))
    nav_nodes = flatten_related_nodes(related_nodes)
    prediction_fn = partial(get_NAV_prediction, method=nav_method, nodes=nav_nodes)
    score_fn = partial(
        get_NAV_scores,
        default_sources=sources,
        hierarchy=hierarchy,
        related_nodes=related_nodes,
        validate_co_located=False,
    )
    return Evaluator(
        base=base,
        experiments=list(experiments),
        prediction_fn=prediction_fn,
        score_fn=score_fn,
        constraints=constraints,
        run_type="NAV",
        hierarchy=hierarchy,
        nav_method=nav_method,
        default_sources=sources,
        generate_defaults=generate_defaults,
        nav_nodes=nav_nodes,
    )


def evaluate_model(evaluator: Evaluator, model: Model) -> EvaluationResult:
    return evaluator.evaluate(model, detail=False)


def export_bnet(model: Model, path: str | Path) -> None:
    path = Path(path)
    if path.suffix != ".bnet":
        path = path.with_suffix(".bnet")
    path.write_text("targets,\tfactors\n" + model.bnet + "\n", encoding="utf-8")


def run_ga(
    start: Model,
    evaluator: Evaluator,
    *,
    total_iter: int,
    per_iter: int,
    keep: int,
    mix: int,
    prob: float | dict[int, float],
    edge_prob: float,
    seed: int | None,
    core: int = 6,
    stop_if_max: bool = True,
    starting_gen: int = 1,
    order_by: list[str] | None = None,
) -> tuple[Candidate, list[float]]:
    """Run the GA and return the best final candidate plus per-iteration scores."""
    if order_by is None:
        order_by = list(DEFAULT_ORDER_BY)

    start_result = evaluator.evaluate(start, model_id=0, detail=False)
    start_cand = Candidate(start, 0, starting_gen, start_result)

    config = GAConfig(
        stop_if_max=stop_if_max,
        starting_gen=starting_gen,
        total_iter=total_iter,
        per_iter=per_iter,
        keep=keep,
        mix=mix,
        prob=prob,
        edge_prob=edge_prob,
        order_by=order_by,
        seed=seed,
        core=core,
    )
    selector = Selector(keep=keep, order_by=order_by)
    reproducer = Reproducer(
        selector=selector,
        constraints=evaluator.constraints,
        starting_id=1,
    )
    outcome = ga_main(start_cand, evaluator, selector, reproducer, config)
    best = outcome.final.population[0]
    scores = [summary.best_score for summary in outcome.history]
    return best, scores
