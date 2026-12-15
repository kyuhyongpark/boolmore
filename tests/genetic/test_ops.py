"""Unit tests for selection, crossover, reproduction, and population helpers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from boolmore.evaluation.score import EvaluationResult
from boolmore.genetic.operators.crossover import mix_models
from boolmore.genetic.operators.reproduction import Reproducer
from boolmore.genetic.population import Candidate, sort_population
from boolmore.genetic.selection import Selector, parent_selection_probability
from boolmore.model import Model


def _primes_ab():
    return {
        "A": [[{"B": 0}], [{"B": 1}]],
        "B": [[{"A": 0}], [{"A": 1}]],
    }


def _primes_ab_flipped():
    return {
        "A": [[{"B": 1}], [{"B": 0}]],
        "B": [[{"A": 1}], [{"A": 0}]],
    }


def _eval(
    *,
    score: float,
    max_score: float = 10.0,
    n_eff_edges: int = 1,
    n_extra_edges: int = 0,
    n_prime_implicants: int = 1,
    n_eff_self_edges: int = 0,
) -> EvaluationResult:
    return EvaluationResult(
        model_id=0,
        max_score=max_score,
        score=score,
        n_eff_edges=n_eff_edges,
        n_eff_self_edges=n_eff_self_edges,
        n_prime_implicants=n_prime_implicants,
        n_extra_edges=n_extra_edges,
        satisfies_constraints=True,
        item_scores=[],
        kind="NAV",
    )


def _candidate(model: Model, *, cid: int, score: float, **kwargs) -> Candidate:
    return Candidate(model, cid, 0, _eval(score=score, **kwargs))


def test_parent_selection_probability_ranks_higher_first():
    pop = [MagicMock(), MagicMock(), MagicMock()]
    p = parent_selection_probability(pop)
    assert list(p) == pytest.approx([3 / 6, 2 / 6, 1 / 6])


def test_selector_survivors_and_parents():
    m = Model.from_primes(_primes_ab())
    pop = [
        _candidate(m, cid=1, score=5, n_extra_edges=2),
        _candidate(m, cid=2, score=9, n_extra_edges=0),
        _candidate(m, cid=3, score=9, n_extra_edges=1),
    ]
    selector = Selector(keep=2, order_by=["n_extra_edges"])
    survivors = selector.select_survivors(pop)
    assert [c.id for c in survivors] == [2, 3]

    with patch("boolmore.genetic.selection.random.choices", return_value=[pop[1]]):
        assert selector.select_single_parent(pop).id == 2

    with patch(
        "boolmore.genetic.selection.np.random.choice",
        return_value=[pop[1], pop[0]],
    ):
        parents = selector.select_parents(pop)
        assert [p.id for p in parents] == [2, 1]


def test_mix_models_seeded_takes_from_parents():
    m1 = Model.from_primes(_primes_ab())
    m2 = Model.from_primes(_primes_ab_flipped())
    mixed = mix_models(m1, m2, seed=0)
    assert set(mixed.rr_dict) == {"A", "B"}
    for node in ("A", "B"):
        assert mixed.rr_dict[node] in (m1.rr_dict[node], m2.rr_dict[node])
        assert mixed.primes[node] in (m1.primes[node], m2.primes[node])


def test_reproducer_asexual_and_sexual():
    m = Model.from_primes(_primes_ab())
    pop = [
        _candidate(m, cid=1, score=8),
        _candidate(m, cid=2, score=7),
    ]
    selector = Selector(keep=2, order_by=["n_extra_edges"])
    constraints = {
        "fixed": [],
        "regulate": {},
        "necessary": {},
        "group": {},
        "possible_constant": [],
    }
    reproducer = Reproducer(selector, constraints)

    with patch(
        "boolmore.genetic.operators.reproduction.mutate_model",
        return_value=m,
    ) as mut:
        kids = reproducer.asexual(pop, prob=0.1, edge_prob=0.0, n=2)
        assert len(kids) == 2
        assert mut.call_count == 2
        assert kids[0].id == 1 and kids[1].id == 2
        assert kids[0].generation == 1

    with patch(
        "boolmore.genetic.operators.reproduction.mix_models",
        return_value=m,
    ) as mix:
        mixed = reproducer.sexual(pop, n=1)
        assert len(mixed) == 1
        assert mix.call_count == 1
        assert mixed[0].id == 3
        assert mixed[0].generation == 1


def test_candidate_info_summary_and_sort():
    m = Model.from_primes(_primes_ab())
    c_hi = _candidate(m, cid=1, score=9, n_extra_edges=2)
    c_lo = _candidate(m, cid=2, score=5, n_extra_edges=0)
    c_tie = _candidate(m, cid=3, score=9, n_extra_edges=0)

    info = c_hi.info()
    assert "# id: 1" in info
    assert "n_eff_edges" in info

    summary = c_hi.summary(["n_extra_edges"])
    assert "id 1" in summary
    assert "n_extra_edges 2" in summary

    bare = Candidate(m, 9, 0, None)
    with pytest.raises(Exception, match="no evaluation result"):
        bare.summary([])

    sorted_pop = sort_population([c_lo, c_hi, c_tie], ["n_extra_edges"])
    assert [c.id for c in sorted_pop] == [3, 1, 2]

    by_score_only = sort_population([c_lo, c_hi], None)
    assert by_score_only[0].id == 1
