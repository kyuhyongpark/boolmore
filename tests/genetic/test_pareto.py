"""Unit tests for multi-objective Pareto ranking and selection."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from boolmore.evaluation.score import EvaluationResult
from boolmore.genetic.algorithm import GAConfig, GAState, GeneticAlgorithm, ga_main
from boolmore.genetic.operators.reproduction import Reproducer
from boolmore.genetic.pareto import (
    collapse_equal_scores,
    first_front,
    nondominated_sort,
    score_dominates,
    scramble_fronts_for_selection,
    select_pareto_survivors,
    sort_population_mo,
)
from boolmore.genetic.population import Candidate
from boolmore.genetic.selection import Selector
from boolmore.model import Model
from boolmore.runner import export_models


def _primes():
    return {
        "A": [[{"B": 0}], [{"B": 1}]],
        "B": [[{"A": 0}], [{"A": 1}]],
    }


def _result(
    score: float,
    partial: float,
    *,
    max_score: float = 10.0,
    partial_max: float = 5.0,
    n_extra_edges: int = 0,
    n_prime_implicants: int = 2,
    model_id: int = 0,
) -> EvaluationResult:
    return EvaluationResult(
        model_id=model_id,
        max_score=max_score,
        score=score,
        n_eff_edges=2,
        n_eff_self_edges=0,
        n_prime_implicants=n_prime_implicants,
        n_extra_edges=n_extra_edges,
        satisfies_constraints=True,
        item_scores=[],
        kind="NAV",
        partial_score=partial,
        partial_max_score=partial_max,
    )


def _cand(
    model: Model,
    cid: int,
    score: float,
    partial: float,
    **kwargs,
) -> Candidate:
    return Candidate(
        model,
        cid,
        0,
        _result(score, partial, model_id=cid, **kwargs),
    )


def test_score_dominates():
    assert score_dominates(9, 4, 8, 4)
    assert score_dominates(8, 5, 8, 4)
    assert not score_dominates(8, 4, 8, 4)
    assert not score_dominates(9, 3, 8, 4)


def test_collapse_equal_scores_keeps_order_by_best():
    model = Model.from_primes(_primes())
    a = _cand(model, 1, 8.0, 3.0, n_extra_edges=5)
    b = _cand(model, 2, 8.0, 3.0, n_extra_edges=1)
    c = _cand(model, 3, 8.0, 3.0, n_extra_edges=1, n_prime_implicants=1)
    d = _cand(model, 4, 7.0, 4.0, n_extra_edges=0)
    kept = collapse_equal_scores([a, b, c, d], ["n_extra_edges", "n_prime_implicants"])
    ids = {c.id for c in kept}
    assert ids == {3, 4}


def test_nondominated_fronts_and_carry():
    model = Model.from_primes(_primes())
    # Front 0 tradeoffs: (9,2), (8,4), (7,5) — after collapse
    a = _cand(model, 1, 9.0, 2.0, n_extra_edges=0)
    b = _cand(model, 2, 8.0, 4.0, n_extra_edges=0)
    c = _cand(model, 3, 7.0, 5.0, n_extra_edges=0)
    # Dominated
    d = _cand(model, 4, 6.0, 3.0, n_extra_edges=0)
    e = _cand(model, 5, 5.0, 1.0, n_extra_edges=0)
    # Same scores as a, worse complexity — collapsed out of fronts
    a_dup = _cand(model, 6, 9.0, 2.0, n_extra_edges=3)

    fronts = nondominated_sort([a, b, c, d, e, a_dup], ["n_extra_edges"])
    assert {x.id for x in fronts[0]} == {1, 2, 3}
    assert 6 not in {x.id for x in fronts[0]}

    # keep=2 → take whole front 0 (3 models)
    survivors = select_pareto_survivors(
        [a, b, c, d, e, a_dup], keep=2, order_by=["n_extra_edges"]
    )
    assert len(survivors) == 3
    assert {x.id for x in survivors} == {1, 2, 3}

    # keep=4 → front0 (3) + front1 (d) at least
    survivors2 = select_pareto_survivors(
        [a, b, c, d, e], keep=4, order_by=["n_extra_edges"]
    )
    assert len(survivors2) >= 4
    assert {1, 2, 3, 4}.issubset({x.id for x in survivors2})


def test_scramble_keeps_front_order():
    model = Model.from_primes(_primes())
    front0 = [
        _cand(model, 1, 9.0, 2.0),
        _cand(model, 2, 8.0, 4.0),
    ]
    front1 = [_cand(model, 3, 5.0, 1.0)]
    ranked = scramble_fronts_for_selection(
        front0 + front1, ["n_extra_edges"]
    )
    assert {ranked[0].id, ranked[1].id} == {1, 2}
    assert ranked[2].id == 3


def test_selector_mo_survivors_and_parents():
    model = Model.from_primes(_primes())
    pop = [
        _cand(model, 1, 9.0, 2.0),
        _cand(model, 2, 8.0, 4.0),
        _cand(model, 3, 5.0, 1.0),
    ]
    selector = Selector(keep=1, order_by=["n_extra_edges"], multi_objective=True)
    survivors = selector.select_survivors(pop)
    assert len(survivors) == 2  # whole front 0
    parent = selector.select_single_parent(survivors)
    assert parent.id in {1, 2}


def test_mo_fixed_offspring_count_when_survivors_exceed_keep():
    model = Model.from_primes(_primes())
    # 3 non-dominated starts, keep=2 → carry 3
    starts = [
        _cand(model, 0, 9.0, 2.0),
        _cand(model, 1, 8.0, 4.0),
        _cand(model, 2, 7.0, 5.0),
    ]
    cfg = GAConfig(
        stop_if_max=False,
        starting_gen=0,
        total_iter=1,
        per_iter=5,
        keep=2,
        mix=0,
        prob=0.0,
        edge_prob=0.0,
        order_by=["n_extra_edges"],
        seed=0,
        core=1,
        multi_objective=True,
    )
    selector = Selector(keep=2, order_by=["n_extra_edges"], multi_objective=True)
    constraints = {
        "fixed": [],
        "regulate": {},
        "necessary": {},
        "group": {},
        "possible_constant": [],
    }
    reproducer = Reproducer(selector, constraints, starting_id=10)
    evaluator = MagicMock()
    evaluator.ldoi_prune = False
    evaluator.nav_method = "min_traps"
    evaluator.evaluate.side_effect = lambda model, model_id=-1, score_threshold=None, detail=True, mo_ref_points=None: _result(
        1.0, 0.5, model_id=model_id
    )

    ga = GeneticAlgorithm(cfg, evaluator, selector, reproducer)
    state0 = GAState(iteration=0, population=ga.initialize_population([], starts))
    assert len(state0.population) == 3

    with patch(
        "boolmore.genetic.algorithm.mutate_model",
        return_value=model,
    ):
        state1 = ga.next_state(state0)

    assert state1.n_evaluated == 5
    assert state1.generated == 5
    assert len(state1.population) == 3 + 5


def test_stop_if_max_requires_both_scores():
    model = Model.from_primes(_primes())
    start = _cand(model, 0, 10.0, 4.0, max_score=10.0, partial_max=5.0)
    cfg = GAConfig(
        stop_if_max=True,
        starting_gen=0,
        total_iter=3,
        per_iter=1,
        keep=1,
        mix=0,
        prob=0.0,
        edge_prob=0.0,
        order_by=["n_extra_edges"],
        seed=0,
        core=1,
        multi_objective=True,
    )
    selector = Selector(keep=1, order_by=["n_extra_edges"], multi_objective=True)
    constraints = {
        "fixed": [],
        "regulate": {},
        "necessary": {},
        "group": {},
        "possible_constant": [],
    }
    reproducer = Reproducer(selector, constraints)
    evaluator = MagicMock()
    evaluator.ldoi_prune = False
    evaluator.nav_method = "min_traps"
    # Offspring never hits both maxima
    evaluator.evaluate.return_value = _result(
        10.0, 4.0, max_score=10.0, partial_max=5.0, model_id=1
    )

    with patch(
        "boolmore.genetic.algorithm.mutate_model",
        return_value=model,
    ):
        outcome = ga_main(start, evaluator, selector, reproducer, cfg)

    assert outcome.final.iteration == 3

    # Now both at max → stop early
    start2 = _cand(model, 0, 10.0, 5.0, max_score=10.0, partial_max=5.0)
    evaluator.evaluate.return_value = _result(
        10.0, 5.0, max_score=10.0, partial_max=5.0, model_id=1
    )
    with patch(
        "boolmore.genetic.algorithm.mutate_model",
        return_value=model,
    ):
        outcome2 = ga_main(start2, evaluator, selector, reproducer, cfg)
    assert outcome2.final.iteration == 1


def test_export_same_exports_first_front():
    model = Model.from_primes(_primes())
    a = _cand(model, 1, 9.0, 2.0)
    b = _cand(model, 2, 8.0, 4.0)
    c = _cand(model, 3, 5.0, 1.0)
    state = GAState(
        iteration=1,
        population=sort_population_mo([a, b, c], ["n_extra_edges"]),
    )
    with patch("boolmore.runner.export_candidate") as export:
        export_models(
            state,
            "run",
            MagicMock(),
            export_same=True,
            multi_objective=True,
            order_by=["n_extra_edges"],
        )
    # representative + other front-0 members
    assert export.call_count == 2
    exported_ids = {call.args[0].id for call in export.call_args_list}
    assert exported_ids == {1, 2}


def test_ga_config_mix_exceeds_per_iter_raises():
    with pytest.raises(ValueError, match="mix <= per_iter"):
        GAConfig(
            stop_if_max=False,
            starting_gen=0,
            total_iter=1,
            per_iter=2,
            keep=1,
            mix=3,
            prob=0.1,
            edge_prob=0.0,
            order_by=[],
            seed=None,
            core=1,
            multi_objective=True,
        )


def test_first_front_helper():
    model = Model.from_primes(_primes())
    a = _cand(model, 1, 9.0, 2.0)
    b = _cand(model, 2, 5.0, 1.0)
    assert {c.id for c in first_front([a, b], [])} == {1}
