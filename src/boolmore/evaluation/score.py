"""Model evaluation: result types, aggregation, and Evaluator."""

from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from boolmore.model import Model
from boolmore.evaluation.metrics import get_model_complexity
from boolmore.evaluation.constraint import check_model_constraints
from boolmore.inference.prediction import get_NAV_upper_bound_prediction
from boolmore.outcome import ComparativeOutcome
from boolmore.types import Assignment, OutcomeType

ItemKind = Literal["NAV", "Phenotype"]
ResultKind = Literal["NAV", "Phenotype", "Mixed"]


@dataclass(frozen=True)
class EvaluationItemScore:
    """Score contribution of a single experiment.

    Attributes
    ----------
    id : int
        Experiment identifier.
    weight : float
        Experiment weight (maximum score if fully agreed).
    agreement : float
        Agreement between prediction and observation in ``[0, 1]``.
    score : float
        Contribution to the model score (may be hierarchy-adjusted for NAV).
    kind : ``"NAV"`` or ``"Phenotype"`` or None
        Evaluation modality for this item.
    hierarchy : int or None
        Number of interventions away from context (NAV only).
    fixes : Assignment or None
        Effective assignment ``context`` overridden by ``intervention`` (NAV only).
    context : Assignment or None
        Background assignment used for hierarchy grouping (NAV only).
    intervention : Assignment or None
        Deviation from context (NAV only).
    observed : str or None
        Observed node name (NAV only).
    outcome : OutcomeType or None
        Experimental outcome label or float range (NAV only).
    predict_value : float or None
        Predicted average value of the observed node (NAV only).
    perturbation : Assignment or None
        Fixed node interventions (phenotype only).
    sources : Assignment or None
        Source-node assignments (phenotype only).
    phenotype : Assignment or None
        Target phenotype assignment (phenotype only).
    expected_exists : bool or None
        Whether the phenotype is expected to exist (phenotype only).
    predicted_exists : bool or None
        Whether a compatible maximal trap space was found (phenotype only).
    maximal_trap_spaces : list of dict of str to int, or None
        Maximal trap spaces compatible with the phenotype (phenotype only).
    metadata : dict of str to str, or None
        Extra experiment metadata columns from the input data.
    """

    id: int
    weight: float
    agreement: float
    score: float
    kind: ItemKind | None = None
    hierarchy: int | None = None
    fixes: Assignment | None = None
    context: Assignment | None = None
    intervention: Assignment | None = None
    observed: str | None = None
    outcome: OutcomeType | None = None
    predict_value: float | None = None
    perturbation: Assignment | None = None
    sources: Assignment | None = None
    phenotype: Assignment | None = None
    expected_exists: bool | None = None
    predicted_exists: bool | None = None
    maximal_trap_spaces: list[dict[str, int]] | None = None
    metadata: dict[str, str] | None = None


def get_result_kind(item_scores: list[EvaluationItemScore]) -> ResultKind:
    """Derive an :class:`EvaluationResult` kind from per-item kinds.

    Returns ``"NAV"`` or ``"Phenotype"`` when every typed item shares that
    kind; otherwise ``"Mixed"`` (including empty lists and untyped items).
    """
    kinds = {item.kind for item in item_scores if item.kind is not None}
    if kinds == {"NAV"}:
        return "NAV"
    if kinds == {"Phenotype"}:
        return "Phenotype"
    return "Mixed"


@dataclass
class EvaluationResult:
    """Aggregated evaluation of one model against a set of experiments.

    Attributes
    ----------
    model_id : int
        Identifier of the evaluated model (e.g. candidate id).
    max_score : float
        Sum of experiment weights.
    score : float
        Sum of per-experiment scores.
    n_eff_edges : int
        Number of effective edges (effective base + effective extra).
    n_eff_self_edges : int
        Number of effective self-edges.
    n_prime_implicants : int
        Total number of prime-implicant literals.
    n_extra_edges : int
        Number of edges beyond the base model.
    satisfies_constraints : bool
        Whether the model satisfies all configured constraints.
    item_scores : list of EvaluationItemScore
        Per-experiment score details. May be empty when evaluation was run
        with ``detail=False`` (scalars and ``kind`` are still valid).
    is_upper_bound : bool
        True when ``score`` is an LDOI optimistic upper bound and full
        ``min_traps`` evaluation was skipped.
    kind : ``"NAV"``, ``"Phenotype"``, or ``"Mixed"``, or None
        Aggregate modality. When ``None`` at init, derived from
        ``item_scores``; pass explicitly when discarding ``item_scores``.
    partial_score : float or None
        Score on the multi-objective subset evaluator, if configured.
    partial_max_score : float or None
        Max score on the multi-objective subset evaluator, if configured.
    """

    model_id: int
    max_score: float
    score: float
    n_eff_edges: int
    n_eff_self_edges: int
    n_prime_implicants: int
    n_extra_edges: int
    satisfies_constraints: bool
    item_scores: list[EvaluationItemScore]
    is_upper_bound: bool = False
    kind: ResultKind | None = None
    partial_score: float | None = None
    partial_max_score: float | None = None

    def __post_init__(self) -> None:
        if self.kind is None:
            self.kind = get_result_kind(self.item_scores)


def get_model_score(
    item_scores: list[EvaluationItemScore],
) -> tuple[float, float]:
    """Aggregate per-experiment scores into ``(max_score, score)``.

    Parameters
    ----------
    item_scores : list of EvaluationItemScore

    Returns
    -------
    max_score : float
        Sum of experiment weights.
    score : float
        Sum of per-experiment scores.
    """
    max_score = sum(item.weight for item in item_scores)
    total_score = sum(item.score for item in item_scores)
    return max_score, total_score


class Evaluator:
    """Evaluate models against experiments using prediction and scoring functions.

    Parameters
    ----------
    base : Model
        Base / reference model (also exposed for GA setup and comparison).
    experiments : list
        Experiments to evaluate against (NAV or phenotype).
    prediction_fn : callable
        ``prediction_fn(primes, experiments) -> predictions``.
    score_fn : callable
        ``score_fn(experiments, predictions) -> list[EvaluationItemScore]``.
    constraints : dict
        Constraint specification passed to :func:`check_model_constraints`.
    run_type : str
        Experiment modality, e.g. ``"NAV"`` or ``"Phenotype"``.
    hierarchy : bool, default True
        Whether NAV scoring applies intervention hierarchy.
    nav_method : str, default "min_traps"
        NAV prediction method (``"min_traps"``, ``"ldoi"``, or
        ``"ldoi_enhanced"``).
    ldoi_prune : bool, default True
        When True and ``nav_method="min_traps"``, optionally skip full
        trap-space scoring if an LDOI optimistic upper bound is already
        below ``score_threshold``.
    default_sources : dict of str to int, optional
        Default source-node settings defining the top of the hierarchy.
    generate_defaults : bool, default False
        Whether default sources were (or should be) inferred from the base model.
    nav_nodes : list of str, optional
        Node names needed for NAV scoring (related siblings). When set, the
        LDOI upper-bound prune path requests only these nodes. ``None`` keeps
        full-network upper-bound predictions.
    """

    def __init__(
        self,
        *,
        base: Model,
        experiments,
        prediction_fn: Callable[..., Any],
        score_fn: Callable[..., list[EvaluationItemScore]],
        constraints: dict,
        run_type: str,
        hierarchy: bool = True,
        nav_method: str = "min_traps",
        ldoi_prune: bool = True,
        default_sources: dict[str, int] | None = None,
        generate_defaults: bool = False,
        nav_nodes: list[str] | None = None,
        partial_evaluator: Evaluator | None = None,
    ):
        self.base = base
        self.experiments = experiments
        self.prediction_fn = prediction_fn
        self.score_fn = score_fn
        self.constraints = constraints
        self.run_type = run_type
        self.hierarchy = hierarchy
        self.nav_method = nav_method
        self.ldoi_prune = ldoi_prune
        self.default_sources = dict(default_sources) if default_sources is not None else {}
        self.generate_defaults = generate_defaults
        self.nav_nodes = list(nav_nodes) if nav_nodes is not None else None
        self.partial_evaluator = partial_evaluator

    @property
    def multi_objective(self) -> bool:
        """True when a partial (subset) evaluator is attached."""
        return self.partial_evaluator is not None

    @staticmethod
    def _validate_comparative_partners(experiments: Sequence[Any]) -> None:
        """Raise if a comparative outcome references an id absent from ``experiments``."""
        by_id = {exp.id: exp for exp in experiments}
        for exp in experiments:
            outcome = getattr(exp, "outcome", None)
            if not isinstance(outcome, ComparativeOutcome):
                continue
            if outcome.other_id not in by_id:
                raise ValueError(
                    f"Comparative outcome for experiment {exp.id} references "
                    f"missing id {outcome.other_id}"
                )

    def with_experiments(self, experiments: Sequence[Any]) -> Evaluator:
        """Return a new evaluator that scores against ``experiments``.

        The returned evaluator does not inherit ``partial_evaluator`` (subset
        evaluators are leaves used for the partial objective only).

        Raises
        ------
        ValueError
            If ``experiments`` is empty, or any comparative outcome references
            an id not present in ``experiments``.
        """
        exps = list(experiments)
        if not exps:
            raise ValueError("experiments must be non-empty")
        self._validate_comparative_partners(exps)
        return Evaluator(
            base=self.base,
            experiments=exps,
            prediction_fn=self.prediction_fn,
            score_fn=self.score_fn,
            constraints=self.constraints,
            run_type=self.run_type,
            hierarchy=self.hierarchy,
            nav_method=self.nav_method,
            ldoi_prune=self.ldoi_prune,
            default_sources=self.default_sources,
            generate_defaults=self.generate_defaults,
            nav_nodes=self.nav_nodes,
        )

    def subset(self, experiment_ids: Collection[int]) -> Evaluator:
        """Return an evaluator restricted to ``experiment_ids`` (stable order).

        Does not recalculate weights. Raise if the filtered list is empty or
        contains a comparative whose partner was dropped; clean ids first with
        :func:`~boolmore.io.nav.ids_with_partners_in_subset` when needed.
        """
        keep = set(experiment_ids)
        filtered = [exp for exp in self.experiments if exp.id in keep]
        return self.with_experiments(filtered)

    def _score_experiments(
        self,
        model: Model,
        experiments: Sequence[Any],
    ) -> tuple[float, float, list[EvaluationItemScore], ResultKind]:
        """Full prediction + score for ``experiments``."""
        predictions = self.prediction_fn(model.primes, experiments)
        item_scores = self.score_fn(experiments, predictions)
        max_score, score = get_model_score(item_scores)
        return max_score, score, item_scores, get_result_kind(item_scores)

    def _upper_bound_experiments(
        self,
        model: Model,
        experiments: Sequence[Any],
    ) -> tuple[float, float, list[EvaluationItemScore]]:
        """LDOI optimistic upper bound for ``experiments``."""
        ub_predictions = get_NAV_upper_bound_prediction(
            model.primes, experiments, nodes=self.nav_nodes
        )
        ub_item_scores = self.score_fn(experiments, ub_predictions)
        max_score, upper_bound = get_model_score(ub_item_scores)
        return max_score, upper_bound, ub_item_scores

    def evaluate(
        self,
        model: Model,
        model_id: int = -1,
        score_threshold: float | None = None,
        *,
        detail: bool = True,
        mo_ref_points: Sequence[tuple[float, float]] | None = None,
    ) -> EvaluationResult:
        """Score ``model`` and return an aggregated :class:`EvaluationResult`.

        Parameters
        ----------
        model : Model
            Model to evaluate.
        model_id : int, default -1
            Identifier stored on the result (e.g. candidate id).
        score_threshold : float or None, default None
            Single-objective LDOI prune gate: when set, ``nav_method`` is
            ``"min_traps"``, and ``ldoi_prune`` is True, compute an LDOI
            optimistic upper bound first. If that bound is strictly below the
            threshold, skip full ``min_traps`` evaluation and return the bound.
        detail : bool, default True
            When False, discard per-experiment ``item_scores`` after
            aggregation (``kind`` and scalar fields are preserved). Use
            during GA selection to avoid retaining large result payloads.
        mo_ref_points : sequence of (whole, partial) pairs, optional
            Multi-objective LDOI prune: when ``partial_evaluator`` is set and
            ``ldoi_prune`` applies, prune if some reference point score-dominates
            the dual upper-bound vector.

        Returns
        -------
        EvaluationResult
        """
        complexity = get_model_complexity(model)
        satisfies_constraints = check_model_constraints(model, self.constraints)

        if not satisfies_constraints:
            print("ERROR: model does not follow constraints")

        partial = self.partial_evaluator
        can_prune = self.ldoi_prune and self.nav_method == "min_traps"

        if can_prune and partial is not None and mo_ref_points is not None:
            max_score, ub_whole, ub_items = self._upper_bound_experiments(
                model, self.experiments
            )
            partial_max, ub_partial, _ = partial._upper_bound_experiments(
                model, partial.experiments
            )
            if any(
                ref_s >= ub_whole
                and ref_p >= ub_partial
                and (ref_s > ub_whole or ref_p > ub_partial)
                for ref_s, ref_p in mo_ref_points
            ):
                return EvaluationResult(
                    model_id=model_id,
                    max_score=max_score,
                    score=ub_whole,
                    n_eff_edges=complexity["n_eff_edges"],
                    n_eff_self_edges=complexity["n_eff_self_edges"],
                    n_prime_implicants=complexity["n_prime_implicants"],
                    n_extra_edges=complexity["n_extra_edges"],
                    satisfies_constraints=satisfies_constraints,
                    item_scores=ub_items if detail else [],
                    is_upper_bound=True,
                    kind=get_result_kind(ub_items),
                    partial_score=ub_partial,
                    partial_max_score=partial_max,
                )

        if can_prune and partial is None and score_threshold is not None:
            max_score, upper_bound, ub_item_scores = self._upper_bound_experiments(
                model, self.experiments
            )
            if upper_bound < score_threshold:
                return EvaluationResult(
                    model_id=model_id,
                    max_score=max_score,
                    score=upper_bound,
                    n_eff_edges=complexity["n_eff_edges"],
                    n_eff_self_edges=complexity["n_eff_self_edges"],
                    n_prime_implicants=complexity["n_prime_implicants"],
                    n_extra_edges=complexity["n_extra_edges"],
                    satisfies_constraints=satisfies_constraints,
                    item_scores=ub_item_scores if detail else [],
                    is_upper_bound=True,
                    kind=get_result_kind(ub_item_scores),
                )

        max_score, score, item_scores, kind = self._score_experiments(
            model, self.experiments
        )

        partial_score = None
        partial_max_score = None
        if partial is not None:
            partial_max_score, partial_score, _, _ = partial._score_experiments(
                model, partial.experiments
            )

        return EvaluationResult(
            model_id=model_id,
            max_score=max_score,
            score=score,
            n_eff_edges=complexity["n_eff_edges"],
            n_eff_self_edges=complexity["n_eff_self_edges"],
            n_prime_implicants=complexity["n_prime_implicants"],
            n_extra_edges=complexity["n_extra_edges"],
            satisfies_constraints=satisfies_constraints,
            item_scores=item_scores if detail else [],
            is_upper_bound=False,
            kind=kind,
            partial_score=partial_score,
            partial_max_score=partial_max_score,
        )


def format_score(result: EvaluationResult) -> str:
    """Format a result score like GA console output.

    Parameters
    ----------
    result : EvaluationResult

    Returns
    -------
    str
        e.g. ``"score: 12.5 / 20 (62.5%)"``; appends partial when present.
    """
    pct = result.score / result.max_score * 100 if result.max_score else 0.0
    text = (
        f"score: {round(result.score, 2)} / {result.max_score} "
        f"({round(pct, 1)}%)"
    )
    if result.partial_score is not None and result.partial_max_score is not None:
        ppct = (
            result.partial_score / result.partial_max_score * 100
            if result.partial_max_score
            else 0.0
        )
        text += (
            f"; partial: {round(result.partial_score, 2)} / "
            f"{result.partial_max_score} ({round(ppct, 1)}%)"
        )
    return text
