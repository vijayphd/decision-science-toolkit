"""Analytic Hierarchy Process (Saaty): priority weights and consistency."""
import numpy as np
import pandas as pd

# Saaty's random consistency index for n = 1..10
RANDOM_INDEX = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41, 9: 1.45, 10: 1.49}


def ahp(matrix, labels=None):
    """Priority weights and consistency for a pairwise comparison matrix.

    matrix: square, positive, reciprocal (a_ji = 1 / a_ij), on Saaty's 1-9 scale.
    Returns a dict with weights (principal eigenvector, summing to 1), lambda_max,
    CI = (lambda_max - n) / (n - 1), and CR = CI / RI. CR <= 0.10 is the usual
    threshold for acceptable consistency.
    """
    A = np.asarray(matrix, dtype=float)
    n = A.shape[0]
    if A.shape != (n, n) or (A <= 0).any():
        raise ValueError("matrix must be square with positive entries")
    if not np.allclose(A * A.T, 1, atol=1e-6):
        raise ValueError("matrix must be reciprocal: a[j][i] = 1 / a[i][j]")
    if n > max(RANDOM_INDEX):
        raise ValueError(f"random index available for n <= {max(RANDOM_INDEX)}")
    vals, vecs = np.linalg.eig(A)
    k = np.argmax(vals.real)
    w = np.abs(vecs[:, k].real)
    w = w / w.sum()
    lam = vals[k].real
    ci = (lam - n) / (n - 1) if n > 2 else 0.0
    ri = RANDOM_INDEX[n]
    cr = ci / ri if ri else 0.0
    labels = labels or [f"C{i + 1}" for i in range(n)]
    return {"weights": pd.Series(w, index=labels), "lambda_max": lam, "CI": ci, "CR": cr,
            "consistent": cr <= 0.10}
