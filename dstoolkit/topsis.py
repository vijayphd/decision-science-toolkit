"""TOPSIS: Technique for Order of Preference by Similarity to Ideal Solution."""
import numpy as np
import pandas as pd


def topsis(data, weights, benefit):
    """Rank alternatives (rows) on criteria (columns).

    data: DataFrame of alternatives x criteria.
    weights: criterion weights (any positive scale; normalised to sum to 1).
    benefit: True for criteria where more is better, False for cost criteria.
    Returns the data with closeness (0 to 1, higher is better) and rank.
    """
    X = data.to_numpy(dtype=float)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    b = np.asarray(benefit, dtype=bool)
    if X.shape[1] != len(w) or len(w) != len(b):
        raise ValueError("one weight and one benefit flag per criterion")
    V = X / np.sqrt((X ** 2).sum(axis=0)) * w          # vector normalisation, then weighting
    ideal = np.where(b, V.max(axis=0), V.min(axis=0))
    anti = np.where(b, V.min(axis=0), V.max(axis=0))
    d_pos = np.sqrt(((V - ideal) ** 2).sum(axis=1))
    d_neg = np.sqrt(((V - anti) ** 2).sum(axis=1))
    closeness = d_neg / (d_pos + d_neg)
    out = data.copy()
    out["closeness"] = closeness
    out["rank"] = pd.Series(closeness, index=data.index).rank(ascending=False, method="min").astype(int)
    return out.sort_values("rank")
