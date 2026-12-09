import pytest

from boolmore.model import Model
from boolmore.evaluation.metrics import compare_model_functions, get_model_complexity


def test_get_model_complexity():
    primes = {
        "A": [
                [{"B":0, "C":1}],
                [{"B": 1},{"C": 0}]
             ],
        "B": [
                [{"A": 0}, {"B": 1}],
                [{"A": 1, "B": 0},]
             ],
        "C": [
                [{"A": 0, "D": 0}],
                [{"A": 1}, {"D": 1}]
             ],
        "D": [
                [{"D": 0}], 
                [{"D": 1}]
             ],
    }

    model = Model.from_primes(primes)

    complexity = get_model_complexity(model)

    assert complexity == {
        "n_eff_edges": 7,
        "n_eff_self_edges": 2,
        "n_prime_implicants": 7,
        "n_extra_edges": 0
    }


def test_get_model_complexity_requires_edges():
    model = Model()
    model.primes = {"A": [[{}], []]}
    model.edges = []
    with pytest.raises(ValueError, match="no edges"):
        get_model_complexity(model)


def test_compare_model_functions():
    primes1 = {
        "A": [[{"B": 0}], [{"B": 1}]],
        "B": [[{"A": 0}], [{"A": 1}]],
    }
    primes2 = {
        "A": [[{"B": 1}], [{"B": 0}]],
        "B": [[{"A": 0}], [{"A": 1}]],
    }
    m1 = Model.from_primes(primes1)
    m2 = Model.from_primes(primes2)
    diffs = compare_model_functions(m1, m2)
    assert set(diffs) == {"A"}
    assert diffs["A"][0] == m1.primes["A"]
    assert diffs["A"][1] == m2.primes["A"]
    assert compare_model_functions(m1, m1) == {}
