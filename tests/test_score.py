from functools import partial
from unittest.mock import patch

import pytest
from pyboolnet.external.bnet2primes import bnet_text2primes

from boolmore.evaluation.nav_score import get_NAV_scores
from boolmore.evaluation.score import (
    EvaluationItemScore,
    EvaluationResult,
    Evaluator,
    get_model_score,
    get_result_kind,
)
from boolmore.evaluation.phenotype_score import get_phenotype_scores
from boolmore.experiment import NAVExperiment, PhenotypeExperiment
from boolmore.inference.prediction import NAVPrediction, PhenotypePrediction
from boolmore.model import Model

_EMPTY_CONSTRAINTS = {
    "fixed": [],
    "regulate": {},
    "necessary": {},
    "group": {},
    "possible_constant": [],
}


def test_get_phenotype_score_match():
    exp = PhenotypeExperiment(
        id=1,
        perturbation=(("A", 1),),
        sources=(("S", 0),),
        phenotype=(("P", 1),),
        expected_exists=True,
        weight=2.0,
        metadata={"note": "ok"},
    )

    pred = PhenotypePrediction(
        id=1,
        perturbation=(("A", 1),),
        sources=(("S", 0),),
        phenotype=(("P", 1),),
        maximal_trap_spaces=[{"P": 1}],
        predicted_exists=True,
    )

    scores = get_phenotype_scores([exp], [pred])
    max_score, score = get_model_score(scores)

    assert scores[0].agreement == 1.0
    assert scores[0].score == 2.0
    assert scores[0].kind == "Phenotype"
    assert scores[0].perturbation == (("A", 1),)
    assert scores[0].sources == (("S", 0),)
    assert scores[0].phenotype == (("P", 1),)
    assert scores[0].expected_exists is True
    assert scores[0].predicted_exists is True
    assert scores[0].maximal_trap_spaces == [{"P": 1}]
    assert scores[0].metadata == {"note": "ok"}
    assert max_score == 2.0
    assert score == 2.0


def test_get_phenotype_score_mismatch():
    exp = PhenotypeExperiment(
        id=1,
        perturbation=(),
        sources=(),
        phenotype=(),
        expected_exists=False,
        weight=3.0,
    )

    pred = PhenotypePrediction(
        id=1,
        perturbation=(),
        sources=(),
        phenotype=(),
        maximal_trap_spaces=[],
        predicted_exists=True,
    )

    scores = get_phenotype_scores([exp], [pred])
    max_score, score = get_model_score(scores)

    assert scores[0].agreement == 0.0
    assert scores[0].score == 0.0
    assert max_score == 3.0
    assert score == 0.0


def test_get_phenotype_score_missing_id():
    exp = PhenotypeExperiment(
        id=1,
        perturbation=(),
        sources=(),
        phenotype=(),
        expected_exists=True,
        weight=1.0,
    )

    pred = PhenotypePrediction(
        id=2,
        perturbation=(),
        sources=(),
        phenotype=(),
        maximal_trap_spaces=[],
        predicted_exists=True,
    )

    with pytest.raises(ValueError):
        get_phenotype_scores([exp], [pred])


def test_get_result_kind():
    nav = EvaluationItemScore(id=1, weight=1.0, agreement=1.0, score=1.0, kind="NAV")
    pheno = EvaluationItemScore(
        id=2, weight=1.0, agreement=1.0, score=1.0, kind="Phenotype"
    )
    untyped = EvaluationItemScore(id=3, weight=1.0, agreement=1.0, score=1.0)

    assert get_result_kind([nav]) == "NAV"
    assert get_result_kind([pheno]) == "Phenotype"
    assert get_result_kind([nav, pheno]) == "Mixed"
    assert get_result_kind([untyped]) == "Mixed"
    assert get_result_kind([]) == "Mixed"

    result = EvaluationResult(
        model_id=0,
        max_score=1.0,
        score=1.0,
        n_eff_edges=0,
        n_eff_self_edges=0,
        n_prime_implicants=0,
        n_extra_edges=0,
        satisfies_constraints=True,
        item_scores=[nav],
    )
    assert result.kind == "NAV"

    stripped = EvaluationResult(
        model_id=0,
        max_score=1.0,
        score=1.0,
        n_eff_edges=0,
        n_eff_self_edges=0,
        n_prime_implicants=0,
        n_extra_edges=0,
        satisfies_constraints=True,
        item_scores=[],
        kind="NAV",
    )
    assert stripped.kind == "NAV"
    assert stripped.item_scores == []


def test_evaluate_detail_false_keeps_scalars_drops_items():
    model = Model.from_primes(bnet_text2primes("A, !A\nB, A\n"))
    experiments = [
        NAVExperiment(id=1, fixes=(), observed="A", outcome="ON", weight=1.0),
    ]

    def fake_full(primes_arg, experiments_arg):
        return {
            (): NAVPrediction(fixes=(), average_values={"A": 1.0, "B": 1.0}),
        }

    evaluator = Evaluator(
        base=model,
        experiments=experiments,
        prediction_fn=fake_full,
        score_fn=partial(get_NAV_scores, default_sources={}, hierarchy=False),
        constraints=_EMPTY_CONSTRAINTS,
        run_type="NAV",
        hierarchy=False,
        nav_method="min_traps",
        ldoi_prune=False,
    )

    detailed = evaluator.evaluate(model, model_id=1, detail=True)
    assert detailed.kind == "NAV"
    assert len(detailed.item_scores) == 1
    assert detailed.score == 1.0

    compact = evaluator.evaluate(model, model_id=1, detail=False)
    assert compact.kind == "NAV"
    assert compact.item_scores == []
    assert compact.score == detailed.score
    assert compact.max_score == detailed.max_score
    assert compact.n_prime_implicants == detailed.n_prime_implicants


def test_evaluator_subset_and_with_experiments():
    from boolmore.outcome import ComparativeOutcome

    model = Model.from_primes(bnet_text2primes("A, !A\nB, A\n"))
    experiments = [
        NAVExperiment(id=1, fixes=(), observed="A", outcome="ON", weight=1.0),
        NAVExperiment(
            id=2,
            fixes=(("B", 1),),
            observed="A",
            outcome=ComparativeOutcome("higher", 3),
            weight=0.5,
        ),
        NAVExperiment(
            id=3,
            fixes=(("B", 0),),
            observed="A",
            outcome=ComparativeOutcome("lower", 2),
            weight=0.5,
        ),
    ]

    def fake_full(primes_arg, experiments_arg):
        return {
            (): NAVPrediction(fixes=(), average_values={"A": 1.0, "B": 0.0}),
            (("B", 1),): NAVPrediction(
                fixes=(("B", 1),), average_values={"A": 1.0, "B": 1.0}
            ),
            (("B", 0),): NAVPrediction(
                fixes=(("B", 0),), average_values={"A": 0.0, "B": 0.0}
            ),
        }

    evaluator = Evaluator(
        base=model,
        experiments=experiments,
        prediction_fn=fake_full,
        score_fn=partial(get_NAV_scores, default_sources={}, hierarchy=False),
        constraints=_EMPTY_CONSTRAINTS,
        run_type="NAV",
        hierarchy=False,
        nav_method="min_traps",
        ldoi_prune=False,
    )

    sub = evaluator.subset([1, 2, 3])
    assert [e.id for e in sub.experiments] == [1, 2, 3]

    only_abs = evaluator.subset([1])
    assert [e.id for e in only_abs.experiments] == [1]
    assert only_abs.evaluate(model).max_score == 1.0

    with pytest.raises(ValueError, match="missing id 3"):
        evaluator.subset([1, 2])

    with pytest.raises(ValueError, match="non-empty"):
        evaluator.with_experiments([])


def test_evaluate_fills_partial_scores_and_mo_prune():
    model = Model.from_primes(bnet_text2primes("A, !A\nB, A\n"))
    whole = [
        NAVExperiment(id=1, fixes=(), observed="A", outcome="ON", weight=2.0),
        NAVExperiment(id=2, fixes=(), observed="B", outcome="ON", weight=1.0),
    ]
    partial_exps = [
        NAVExperiment(id=1, fixes=(), observed="A", outcome="ON", weight=3.0),
    ]

    def fake_full(primes_arg, experiments_arg):
        return {
            (): NAVPrediction(fixes=(), average_values={"A": 1.0, "B": 1.0}),
        }

    whole_ev = Evaluator(
        base=model,
        experiments=whole,
        prediction_fn=fake_full,
        score_fn=partial(get_NAV_scores, default_sources={}, hierarchy=False),
        constraints=_EMPTY_CONSTRAINTS,
        run_type="NAV",
        hierarchy=False,
        nav_method="min_traps",
        ldoi_prune=False,
    )
    partial_ev = Evaluator(
        base=model,
        experiments=partial_exps,
        prediction_fn=fake_full,
        score_fn=partial(get_NAV_scores, default_sources={}, hierarchy=False),
        constraints=_EMPTY_CONSTRAINTS,
        run_type="NAV",
        hierarchy=False,
        nav_method="min_traps",
        ldoi_prune=False,
    )
    whole_ev.partial_evaluator = partial_ev

    result = whole_ev.evaluate(model, detail=False)
    assert result.score == 3.0
    assert result.max_score == 3.0
    assert result.partial_score == 3.0
    assert result.partial_max_score == 3.0
    assert result.item_scores == []

    # MO prune: survivor dominates optimistic UB → upper-bound result
    whole_ev.ldoi_prune = True
    with patch(
        "boolmore.evaluation.score.get_NAV_upper_bound_prediction",
        return_value={
            (): NAVPrediction(fixes=(), average_values={"A": 0.0, "B": 0.0}),
        },
    ):
        pruned = whole_ev.evaluate(
            model,
            detail=False,
            mo_ref_points=[(3.0, 3.0)],
        )
    assert pruned.is_upper_bound is True
    assert pruned.partial_score is not None
