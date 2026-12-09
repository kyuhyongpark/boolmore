"""Pareto fronts for two-objective (whole + partial) GA ranking."""

from __future__ import annotations

import random

from boolmore.genetic.population import Candidate


def _scores(candidate: Candidate) -> tuple[float, float]:
    result = candidate.eval_result
    if result is None:
        raise ValueError("candidate has no evaluation result")
    if result.partial_score is None:
        raise ValueError("candidate missing partial_score for multi-objective ranking")
    return result.score, result.partial_score


def score_dominates(
    a_score: float,
    a_partial: float,
    b_score: float,
    b_partial: float,
) -> bool:
    """True if A score-dominates B (maximize both; at least one strict)."""
    return (
        a_score >= b_score
        and a_partial >= b_partial
        and (a_score > b_score or a_partial > b_partial)
    )


def _order_by_key(
    candidate: Candidate,
    order_by: list[str],
) -> tuple:
    """Ascending complexity key, then lowest id as final tie-break."""
    result = candidate.eval_result
    if result is None:
        raise ValueError("candidate has no evaluation result")
    return tuple(getattr(result, attr) for attr in order_by) + (candidate.id,)


def collapse_equal_scores(
    population: list[Candidate],
    order_by: list[str],
) -> list[Candidate]:
    """Keep one model per exact ``(score, partial_score)`` via ``order_by`` then id."""
    best_by_scores: dict[tuple[float, float], Candidate] = {}
    for candidate in population:
        key = _scores(candidate)
        prev = best_by_scores.get(key)
        if prev is None or _order_by_key(candidate, order_by) < _order_by_key(
            prev, order_by
        ):
            best_by_scores[key] = candidate
    return list(best_by_scores.values())


def nondominated_sort(
    population: list[Candidate],
    order_by: list[str] | None = None,
) -> list[list[Candidate]]:
    """Return Pareto fronts (front 0 first) after equal-score collapse.

    Complexity is not a Pareto objective; equal dual scores collapse to the
    single ``order_by`` (then id) winner before non-dominated sorting.
    """
    if order_by is None:
        order_by = []
    if not population:
        return []

    collapsed = collapse_equal_scores(population, order_by)
    remaining = list(collapsed)
    fronts: list[list[Candidate]] = []

    while remaining:
        front: list[Candidate] = []
        for candidate in remaining:
            s, p = _scores(candidate)
            dominated = False
            for other in remaining:
                if other is candidate:
                    continue
                os, op = _scores(other)
                if score_dominates(os, op, s, p):
                    dominated = True
                    break
            if not dominated:
                front.append(candidate)
        if not front:
            # Should not happen; guard against infinite loop on bad data.
            fronts.append(remaining)
            break
        fronts.append(front)
        front_ids = {c.id for c in front}
        remaining = [c for c in remaining if c.id not in front_ids]

    return fronts


def select_pareto_survivors(
    population: list[Candidate],
    keep: int,
    order_by: list[str] | None = None,
) -> list[Candidate]:
    """Carry whole Pareto fronts until at least ``keep`` survivors."""
    if order_by is None:
        order_by = []
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep}")
    fronts = nondominated_sort(population, order_by)
    survivors: list[Candidate] = []
    for front in fronts:
        if survivors and len(survivors) >= keep:
            break
        survivors.extend(front)
    return sort_population_mo(survivors, order_by)


def _score_vector_ranks(
    population: list[Candidate],
    order_by: list[str],
) -> dict[tuple[float, float], int]:
    """Map ``(score, partial_score)`` → front index using collapsed non-dom sort."""
    fronts = nondominated_sort(population, order_by)
    return {_scores(candidate): rank for rank, front in enumerate(fronts) for candidate in front}


def sort_population_mo(
    population: list[Candidate],
    order_by: list[str] | None = None,
) -> list[Candidate]:
    """Total order for display: front rank, scores desc, then ``order_by``.

    Keeps every candidate (equal-score collapse applies only to survivor
    selection / exported fronts, not to the working generation list).
    """
    if order_by is None:
        order_by = []
    if not population:
        return []
    ranks = _score_vector_ranks(population, order_by)
    return sorted(
        population,
        key=lambda c: (
            ranks[_scores(c)],
            -_scores(c)[0],
            -_scores(c)[1],
            _order_by_key(c, order_by),
        ),
    )


def scramble_fronts_for_selection(
    population: list[Candidate],
    order_by: list[str] | None = None,
) -> list[Candidate]:
    """Fronts in rank order; models scrambled randomly within each front.

    Uses collapsed fronts (one model per score vector) so parent pools match
    survivor carry.
    """
    if order_by is None:
        order_by = []
    fronts = nondominated_sort(population, order_by)
    ordered: list[Candidate] = []
    for front in fronts:
        shuffled = list(front)
        random.shuffle(shuffled)
        ordered.extend(shuffled)
    return ordered


def pareto_rank_map(
    population: list[Candidate],
    order_by: list[str] | None = None,
) -> dict[int, int]:
    """Map candidate id → front index (0 = first front) by score vector."""
    if order_by is None:
        order_by = []
    ranks = _score_vector_ranks(population, order_by)
    return {candidate.id: ranks[_scores(candidate)] for candidate in population}


def first_front(
    population: list[Candidate],
    order_by: list[str] | None = None,
) -> list[Candidate]:
    """Return front 0 after equal-score collapse (empty if population empty)."""
    fronts = nondominated_sort(population, order_by)
    return fronts[0] if fronts else []
