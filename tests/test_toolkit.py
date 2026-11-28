"""Checks against textbook values. Run with `python -m pytest` or `python tests/test_toolkit.py`."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dstoolkit import ahp, assignment, decision_criteria, evpi, mm1, mmc, rollback, topsis, transportation  # noqa: E402


def test_ahp_consistent_matrix():
    w = np.array([0.5, 0.3, 0.2])
    A = w[:, None] / w[None, :]                 # perfectly consistent
    r = ahp(A, ["a", "b", "c"])
    assert np.allclose(r["weights"].to_numpy(), w)
    assert abs(r["CR"]) < 1e-9 and r["consistent"]


def test_ahp_inconsistent_matrix_flagged():
    A = [[1, 9, 1 / 9], [1 / 9, 1, 9], [9, 1 / 9, 1]]   # circular preferences
    assert not ahp(A)["consistent"]


def test_topsis_dominant_alternative_wins():
    data = pd.DataFrame({"quality": [9, 5, 3], "cost": [10, 20, 30]}, index=["A", "B", "C"])
    out = topsis(data, [1, 1], [True, False])
    assert out.index[0] == "A" and math.isclose(out.loc["A", "closeness"], 1.0)
    assert math.isclose(out.loc["C", "closeness"], 0.0, abs_tol=1e-12)


def test_decision_criteria_and_evpi():
    P = pd.DataFrame({"high": [200, 100, 0], "low": [-180, -20, 0]}, index=["large", "medium", "none"])
    scores, choice = decision_criteria(P, alpha=0.5, probabilities=[0.5, 0.5])
    assert choice["maximax"] == "large" and choice["maximin"] == "none"
    assert choice["max regret"] == "medium" and choice["EMV"] == "medium"
    assert math.isclose(scores.loc["medium", "EMV"], 40)
    e = evpi(P, [0.5, 0.5])
    assert math.isclose(e["EV with perfect information"], 100) and math.isclose(e["EVPI"], 60)


def test_rollback():
    tree = {"decision": {"launch": {"cost": 50, "then": {"chance": [(0.6, 200), (0.4, 0)]}},
                         "do nothing": 0}}
    value, plan = rollback(tree)
    assert math.isclose(value, 70) and plan == ["root: launch"]
    assert rollback({"chance": [(0.5, np.int64(10)), (0.5, np.float64(0))]})[0] == 5   # numpy payoffs


def test_mm1_textbook():
    r = mm1(4, 5)
    assert math.isclose(r["L (in system)"], 4) and math.isclose(r["Lq (in queue)"], 3.2)
    assert math.isclose(r["W (time in system)"], 1) and math.isclose(r["Wq (time in queue)"], 0.8)


def test_mmc_erlang_c_and_reduces_to_mm1():
    r = mmc(1, 1, 2)
    assert math.isclose(r["P(system empty)"], 1 / 3) and math.isclose(r["Lq (in queue)"], 1 / 3)
    assert math.isclose(r["P(wait)"], 1 / 3)
    one, single = mmc(4, 5, 1), mm1(4, 5)
    assert math.isclose(one["Lq (in queue)"], single["Lq (in queue)"])


def test_transportation_balanced_and_unbalanced():
    C = pd.DataFrame([[4, 6], [5, 3]], index=["S1", "S2"], columns=["D1", "D2"])
    plan, cost = transportation(C, [30, 20], [30, 20])
    assert math.isclose(cost, 30 * 4 + 20 * 3)
    plan, cost = transportation(C, [40, 20], [30, 20])
    assert "(unused supply)" in plan.columns and math.isclose(plan.to_numpy().sum(), 60)


def test_assignment_known_optimum():
    C = pd.DataFrame([[9, 2, 7], [6, 4, 3], [5, 8, 1]], index=list("ABC"), columns=list("XYZ"))
    pairs, total = assignment(C)
    assert total == 2 + 6 + 1


if __name__ == "__main__":
    tests = [f for n, f in sorted(globals().items()) if n.startswith("test_")]
    for t in tests:
        t()
    print(f"{len(tests)} tests passed")
