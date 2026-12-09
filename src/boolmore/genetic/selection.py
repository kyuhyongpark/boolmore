import random

import numpy as np

from boolmore.genetic.pareto import (
    scramble_fronts_for_selection,
    select_pareto_survivors,
    sort_population_mo,
)
from boolmore.genetic.population import Candidate, sort_population


class Selector:
    def __init__(
        self,
        keep: int,
        order_by: list[str],
        *,
        multi_objective: bool = False,
    ):
        self.keep = keep
        self.order_by = order_by
        self.multi_objective = multi_objective

    def select_survivors(self, population: list[Candidate]):
        if self.multi_objective:
            return select_pareto_survivors(population, self.keep, self.order_by)
        population = sort_population(population, self.order_by)
        return population[: self.keep]

    def select_single_parent(self, population):
        ranked = self._rank_for_parents(population)
        p = parent_selection_probability(ranked)
        return random.choices(ranked, weights=p, k=1)[0]

    def select_parents(self, population):
        ranked = self._rank_for_parents(population)
        p = parent_selection_probability(ranked)
        return np.random.choice(ranked, size=2, replace=False, p=p)

    def _rank_for_parents(self, population: list[Candidate]) -> list[Candidate]:
        if self.multi_objective:
            return scramble_fronts_for_selection(population, self.order_by)
        return sort_population(population, self.order_by)

    def sort_population(self, population: list[Candidate]) -> list[Candidate]:
        """Rank population for display / representative best."""
        if self.multi_objective:
            return sort_population_mo(population, self.order_by)
        return sort_population(population, self.order_by)


def parent_selection_probability(population: list[Candidate]):
    weights = list(range(1, len(population) + 1))
    weights.reverse()
    p = np.array(weights) / np.sum(np.array(weights))
    return p
