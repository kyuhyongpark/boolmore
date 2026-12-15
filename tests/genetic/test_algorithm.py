"""Focused unit tests for the genetic algorithm core."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from boolmore.evaluation.score import EvaluationResult
from boolmore.genetic.algorithm import (
    GAConfig,
    GAState,
    GeneticAlgorithm,
    _ReproduceJob,
    _generation_summary,
    _reproduce_and_evaluate,
    format_iteration_summary,
    ga_main,
)
from boolmore.genetic.operators.reproduction import Reproducer
from boolmore.genetic.population import Candidate
from boolmore.genetic.selection import Selector
from boolmore.model import Model


def _primes():
    return {
        "A": [[{"B": 0}], [{"B": 1}]],
        "B": [[{"A": 0}], [{"A": 1}]],
    }


def _result(score: float, max_score: float = 10.0, **kwargs) -> EvaluationResult:
    return EvaluationResult(
        model_id=kwargs.pop("model_id", 0),
        max_score=max_score,
        score=score,
        n_eff_edges=kwargs.pop("n_eff_edges", 2),
        n_eff_self_edges=0,
        n_prime_implicants=2,
        n_extra_edges=kwargs.pop("n_extra_edges", 0),
        satisfies_constraints=True,
        item_scores=[],
        kind="NAV",
        **kwargs,
    )


def test_ga_config_prob_list_float_and_dict():
    cfg = GAConfig(
        stop_if_max=True,
        starting_gen=0,
        total_iter=4,
        per_iter=2,
        keep=1,
        mix=0,
        prob=0.2,
        edge_prob=0.0,
        order_by=[],
        seed=0,
        core=1,
    )
    assert cfg.prob_list == [0.2, 0.2, 0.2, 0.2]

    cfg2 = GAConfig(
        stop_if_max=True,
        starting_gen=0,
        total_iter=5,
        per_iter=2,
        keep=1,
        mix=0,
        prob={1: 0.5, 3: 0.1},
        edge_prob=0.0,
        order_by=[],
        seed=None,
        core=1,
    )
    assert cfg2.prob_list == [0.5, 0.5, 0.1, 0.1, 0.1]

    with pytest.raises(AssertionError):
        GAConfig(
            stop_if_max=True,
            starting_gen=0,
            total_iter=2,
            per_iter=1,
            keep=1,
            mix=0,
            prob={2: 0.1},
            edge_prob=0.0,
            order_by=[],
            seed=None,
            core=1,
        )


def test_initialize_population_and_summaries():
    model = Model.from_primes(_primes())
    start = Candidate(model, 0, 0, _result(4.0))
    cfg = GAConfig(
        stop_if_max=False,
        starting_gen=0,
        total_iter=2,
        per_iter=3,
        keep=2,
        mix=0,
        prob=0.1,
        edge_prob=0.0,
        order_by=["n_extra_edges"],
        seed=0,
        core=1,
    )
    ga = GeneticAlgorithm(cfg, MagicMock(), Selector(2, ["n_extra_edges"]), MagicMock())
    pop = ga.initialize_population([], [start])
    assert len(pop) == 2
    assert all(c is start for c in pop)

    hi = Candidate(model, 1, 0, _result(9.0, n_extra_edges=2))
    lo = Candidate(model, 2, 0, _result(3.0, n_extra_edges=0))
    mid = Candidate(model, 3, 0, _result(6.0, n_extra_edges=1))
    truncated = ga.initialize_population([], [lo, hi, mid])
    assert len(truncated) == 2
    assert truncated[0] is hi
    assert truncated[1] is mid

    pad_cfg = GAConfig(
        stop_if_max=False,
        starting_gen=0,
        total_iter=1,
        per_iter=1,
        keep=3,
        mix=0,
        prob=0.1,
        edge_prob=0.0,
        order_by=["n_extra_edges"],
        seed=0,
        core=1,
    )
    pad_ga = GeneticAlgorithm(
        pad_cfg, MagicMock(), Selector(3, ["n_extra_edges"]), MagicMock()
    )
    padded = pad_ga.initialize_population([], [hi, lo])
    assert len(padded) == 3
    assert padded[0] is hi
    assert padded[1] is lo
    assert padded[2] is hi

    with pytest.raises(ValueError, match="non-empty"):
        ga.initialize_population([], [])

    state = GAState(iteration=1, population=[start], generated=3, n_evaluated=3)
    summary = _generation_summary(state, ["n_extra_edges"])
    assert summary.best_id == 0
    assert summary.best_score == 4.0
    assert summary.order_by_values == {"n_extra_edges": 0}

    line = format_iteration_summary(
        state,
        ["n_extra_edges"],
        total_iter=2,
        per_iter=3,
    )
    assert "iter 1/2" in line
    assert "best id" in line
    assert "n_extra_edges 0" in line

    bare = GAState(iteration=0, population=[Candidate(model, 1, 0, None)])
    with pytest.raises(ValueError, match="no evaluation result"):
        _generation_summary(bare, [])


def test_reproduce_and_evaluate_paths():
    model = Model.from_primes(_primes())
    evaluator = MagicMock()
    evaluator.evaluate.return_value = _result(6.0, model_id=5)

    sexual = _ReproduceJob(
        kind="sexual",
        model_id=5,
        generation=2,
        parent1=model,
        parent2=None,
    )
    with pytest.raises(ValueError, match="requires parent2"):
        _reproduce_and_evaluate(sexual, {}, evaluator, None)

    asexual = _ReproduceJob(
        kind="asexual",
        model_id=5,
        generation=2,
        parent1=model,
        prob=None,
        edge_prob=0.0,
    )
    with pytest.raises(ValueError, match="requires prob"):
        _reproduce_and_evaluate(asexual, {}, evaluator, None)

    with patch(
        "boolmore.genetic.algorithm.mix_models",
        return_value=model,
    ):
        job = _ReproduceJob(
            kind="sexual",
            model_id=5,
            generation=2,
            parent1=model,
            parent2=model,
            seed=1,
        )
        cand = _reproduce_and_evaluate(job, {}, evaluator, None)
        assert cand.id == 5
        assert cand.eval_result.score == 6.0

    with patch(
        "boolmore.genetic.algorithm.mutate_model",
        return_value=model,
    ):
        job = _ReproduceJob(
            kind="asexual",
            model_id=7,
            generation=3,
            parent1=model,
            prob=0.1,
            edge_prob=0.0,
            seed=2,
        )
        cand = _reproduce_and_evaluate(job, {"fixed": []}, evaluator, 1.0)
        assert cand.id == 7
        evaluator.evaluate.assert_called()


def test_ga_main_short_run_with_mocks():
    model = Model.from_primes(_primes())
    start = Candidate(model, 0, 0, _result(10.0, max_score=10.0))
    constraints = {
        "fixed": [],
        "regulate": {},
        "necessary": {},
        "group": {},
        "possible_constant": [],
    }
    selector = Selector(keep=1, order_by=["n_extra_edges"])
    reproducer = Reproducer(selector, constraints)
    evaluator = MagicMock()
    evaluator.ldoi_prune = False
    evaluator.nav_method = "min_traps"
    evaluator.evaluate.return_value = _result(10.0, max_score=10.0, model_id=1)

    cfg = GAConfig(
        stop_if_max=True,
        starting_gen=0,
        total_iter=2,
        per_iter=1,
        keep=1,
        mix=0,
        prob=0.0,
        edge_prob=0.0,
        order_by=["n_extra_edges"],
        seed=0,
        core=1,
    )

    seen = []

    def on_gen(state):
        seen.append(state.iteration)

    with patch(
        "boolmore.genetic.algorithm.mutate_model",
        return_value=model,
    ):
        outcome = ga_main(
            start,
            evaluator,
            selector,
            reproducer,
            cfg,
            on_generation=on_gen,
        )

    assert outcome.final.iteration >= 1
    assert len(outcome.history) >= 1
    assert seen
    assert outcome.final.population[0].eval_result.score == 10.0

    second = Candidate(model, 1, 0, _result(8.0, max_score=10.0))
    multi_cfg = GAConfig(
        stop_if_max=False,
        starting_gen=0,
        total_iter=1,
        per_iter=1,
        keep=2,
        mix=0,
        prob=0.0,
        edge_prob=0.0,
        order_by=["n_extra_edges"],
        seed=0,
        core=1,
    )
    multi_selector = Selector(keep=2, order_by=["n_extra_edges"])
    multi_reproducer = Reproducer(multi_selector, constraints, starting_id=2)
    with patch(
        "boolmore.genetic.algorithm.mutate_model",
        return_value=model,
    ):
        multi = ga_main(
            [start, second],
            evaluator,
            multi_selector,
            multi_reproducer,
            multi_cfg,
        )
    assert len(multi.final.population) >= 1
    assert multi.final.generated >= 1
