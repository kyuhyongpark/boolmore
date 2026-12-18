"""Shared helpers for paper benchmarks and synthetic NAV data generation."""

from __future__ import annotations

import os
import random
from collections.abc import Sequence
from functools import partial
from pathlib import Path

from pyboolnet.interaction_graphs import primes2igraph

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
from boolmore.types import FixesType, PrimeType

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


def _source_nodes(primes: dict[str, PrimeType]) -> list[str]:
    return [
        node
        for node, node_primes in primes.items()
        if node_primes == [[{node: 0}], [{node: 1}]]
    ]


def _constant_nodes(primes: dict[str, PrimeType]) -> list[str]:
    return [
        node
        for node, node_primes in primes.items()
        if node_primes == [[{}], []] or node_primes == [[], [{}]]
    ]


def _outcome_from_value(value: float) -> str:
    if value < 0.0001:
        return "OFF"
    if value < 0.33:
        return "OFF/Some"
    if value < 0.67:
        return "Some"
    if value < 0.9999:
        return "Some/ON"
    if value < 1.0001:
        return "ON"
    print("Unexpected value", value)
    raise Exception("Unexpected experiment output")


def generate_experiments(
    primes: dict[str, PrimeType],
    n_exps: int | None = None,
    seed: int | None = None,
    export: bool = False,
    file_name: str = "artificial_experiments.tsv",
) -> tuple[list[NAVExperiment], list[FixesType]]:
    """Generate artificial NAV experiments from a ground-truth primes dict.

    An intervention consists of fixing multiple nodes. This always includes all
    source nodes. Other nodes are included with a probability of 1/N_other.

    Observed nodes have sink nodes as priority. Other nodes are included with a
    probability of 1/N_other in a single iteration. Constant nodes are not
    observed. If the same fixes are generated multiple times, more nodes can be
    observed for that fixes.
    """
    if n_exps is None:
        n_exps = 10 * len(primes)

    if seed is not None:
        random.seed(seed)

    source_vars = _source_nodes(primes)
    constants = _constant_nodes(primes)

    igraph = primes2igraph(primes)
    sinks = [node for node, out_degree in igraph.out_degree if out_degree == 0]

    other_nodes = [
        node for node in primes if node not in source_vars and node not in sinks
    ]
    n_other = len(other_nodes)

    fixes_list_temp: list[FixesType] = []
    observed_by_fixes: dict[FixesType, set[str]] = {}
    n = 0
    while n < n_exps:
        fixed_nodes = source_vars.copy()
        if n_other:
            for node in other_nodes:
                if random.random() < 1 / n_other:
                    fixed_nodes.append(node)

        fixes = tuple(sorted((node, random.randrange(2)) for node in fixed_nodes))

        if fixes not in observed_by_fixes:
            fixes_list_temp.append(fixes)
            observed_by_fixes[fixes] = set()

        observed_nodes = sinks.copy()
        if n_other:
            for node in other_nodes:
                if (
                    random.random() < 1 / n_other
                    and node not in fixed_nodes
                    and node not in constants
                ):
                    observed_nodes.append(node)

        observed_by_fixes[fixes].update(observed_nodes)

        n = sum(len(nodes) for nodes in observed_by_fixes.values())

    fixes_list_temp = [fixes for fixes in fixes_list_temp if observed_by_fixes[fixes]]
    observed_by_fixes = {
        fixes: nodes for fixes, nodes in observed_by_fixes.items() if nodes
    }

    dummy_exps = []
    dummy_id = 0
    for fixes in fixes_list_temp:
        for observed_node in observed_by_fixes[fixes]:
            dummy_id += 1
            dummy_exps.append(
                NAVExperiment(
                    id=dummy_id,
                    observed=observed_node,
                    outcome="ON",
                    fixes=fixes,
                )
            )
    predictions = get_NAV_prediction(primes, dummy_exps, method="min_traps")

    experiments: list[NAVExperiment] = []
    exp_id = 0
    for fixes in fixes_list_temp:
        for observed_node in sorted(observed_by_fixes[fixes]):
            exp_id += 1
            value = predictions[fixes].average_values[observed_node]
            if value is None:
                print("Unexpected value", value)
                raise Exception("Unexpected experiment output")
            experiments.append(
                NAVExperiment(
                    id=exp_id,
                    observed=observed_node,
                    outcome=_outcome_from_value(value),
                    fixes=fixes,
                    weight=1.0,
                )
            )

    while len(experiments) > n_exps:
        experiments.remove(random.choice(experiments))

    fixes_list: list[FixesType] = []
    for exp in experiments:
        if exp.fixes not in fixes_list:
            fixes_list.append(exp.fixes)

    if export:
        export_exps(primes, experiments, file_name)

    return experiments, sorted(fixes_list)


def export_exps(
    primes: dict[str, PrimeType],
    experiments: list[NAVExperiment],
    file_name: str = "artificial_experiments.tsv",
) -> None:
    """Export NAV experiments in the historical TSV layout."""
    source_vars = _source_nodes(primes)

    with open(file_name, "w", encoding="utf-8") as fp:
        fp.write("ID\tScore\tSource\tPerturbation\tObserved node\tCategorization\n")
        for exp in experiments:
            sources = []
            interv = []
            for node, value in exp.fixes:
                if node in source_vars:
                    sources.append(f"{node}={value}")
                elif value == 1:
                    interv.append(f"{node} CA")
                else:
                    interv.append(f"{node} KO")
            fp.write(f"{exp.id}\t")
            fp.write(f"{exp.weight}\t")
            fp.write(",".join(sources) + "\t")
            fp.write(",".join(interv) + "\t")
            fp.write(f"{exp.observed}\t")
            fp.write(f"{exp.outcome}\n")

    print("Exported generated experiments to", os.path.abspath(file_name))


def _with_weight(exp: NAVExperiment, weight: float) -> NAVExperiment:
    return NAVExperiment(
        id=exp.id,
        observed=exp.observed,
        outcome=exp.outcome,
        context=exp.context,
        intervention=exp.intervention,
        weight=weight,
        metadata=exp.metadata,
    )


def train_and_valid(
    experiments: list[NAVExperiment],
    ratio: float | None = None,
    valid_ids: list[int] | None = None,
    seed: int | None = None,
) -> tuple[list[NAVExperiment], list[NAVExperiment], list[int]]:
    """Split artificial experiments into training and validation sets.

    The validation set contains every experiment. Training rows keep weight 0
    so hierarchy scoring still sees the full experiment list.
    """
    if seed is not None:
        random.seed(seed)

    ids = [exp.id for exp in experiments]
    if ratio is not None:
        n_valid = int(len(experiments) * ratio)
        valid_ids = sorted(random.sample(ids, n_valid))
    else:
        assert valid_ids is not None, "either ratio or valid_ids should be given"

    training_exps = [exp for exp in experiments if exp.id not in valid_ids]
    validation_exps = [
        exp if exp.id in valid_ids else _with_weight(exp, 0.0)
        for exp in experiments
    ]
    return training_exps, validation_exps, sorted(valid_ids)
