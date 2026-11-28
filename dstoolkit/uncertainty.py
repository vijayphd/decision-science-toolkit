"""Decisions under uncertainty and risk from a payoff table."""
import numpy as np
import pandas as pd


def decision_criteria(payoffs, alpha=0.6, probabilities=None):
    """Apply the classic criteria to a payoff table (rows = alternatives, columns = states).

    Payoffs are gains (higher is better). alpha is the Hurwicz coefficient of optimism.
    If probabilities are given, expected monetary value (EMV) is added.
    Returns a table of each alternative's score under each criterion and the choice per criterion.
    """
    P = payoffs.astype(float)
    regret = P.max(axis=0) - P
    scores = pd.DataFrame({
        "maximax": P.max(axis=1),
        "maximin": P.min(axis=1),
        f"Hurwicz (alpha={alpha})": alpha * P.max(axis=1) + (1 - alpha) * P.min(axis=1),
        "Laplace": P.mean(axis=1),
        "max regret": regret.max(axis=1),
    })
    if probabilities is not None:
        p = np.asarray(probabilities, dtype=float)
        if not np.isclose(p.sum(), 1):
            raise ValueError("probabilities must sum to 1")
        scores["EMV"] = P.to_numpy() @ p
    choice = {c: (scores[c].idxmin() if c == "max regret" else scores[c].idxmax()) for c in scores}
    return scores, pd.Series(choice, name="choice")


def evpi(payoffs, probabilities):
    """Expected value of perfect information: EV with perfect information minus the best EMV."""
    p = np.asarray(probabilities, dtype=float)
    P = payoffs.to_numpy(dtype=float)
    best_emv = (P @ p).max()
    ev_pi = (P.max(axis=0) * p).sum()
    return {"best EMV": best_emv, "EV with perfect information": ev_pi, "EVPI": ev_pi - best_emv}
