"""Transportation and assignment problems."""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment, linprog


def transportation(costs, supply, demand):
    """Least-cost shipping plan. costs: DataFrame (sources x destinations).

    Unbalanced problems get a dummy source or destination with zero cost, which
    shows up in the plan as unmet demand or unused supply.
    """
    C = costs.astype(float).copy()
    s, d = pd.Series(supply, index=C.index, dtype=float), pd.Series(demand, index=C.columns, dtype=float)
    if s.sum() > d.sum():
        C["(unused supply)"] = 0.0
        d["(unused supply)"] = s.sum() - d.sum()
    elif d.sum() > s.sum():
        C.loc["(unmet demand)"] = 0.0
        s["(unmet demand)"] = d.sum() - s.sum()
    m, n = C.shape
    A_eq = np.zeros((m + n, m * n))
    for i in range(m):
        A_eq[i, i * n:(i + 1) * n] = 1           # each source ships its supply
    for j in range(n):
        A_eq[m + j, j::n] = 1                    # each destination receives its demand
    res = linprog(C.to_numpy().ravel(), A_eq=A_eq, b_eq=np.r_[s.to_numpy(), d.to_numpy()], method="highs")
    if res.status != 0:
        raise RuntimeError(res.message)
    plan = pd.DataFrame(res.x.reshape(m, n).round(6) + 0.0, index=C.index, columns=C.columns)   # + 0.0 clears -0.0
    return plan, float(res.fun)


def assignment(costs, maximise=False):
    """Optimal one-to-one assignment (Hungarian method). Rectangular tables are allowed."""
    rows, cols = linear_sum_assignment(costs.to_numpy(dtype=float), maximize=maximise)
    pairs = pd.DataFrame({"assign": costs.index[rows], "to": costs.columns[cols],
                          "value": costs.to_numpy()[rows, cols]})
    return pairs, float(pairs["value"].sum())
