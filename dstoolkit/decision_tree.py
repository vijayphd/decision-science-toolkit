"""Roll back a decision tree to find expected values and the best strategy.

A tree is built from three kinds of node:
- a number: a terminal payoff;
- {"decision": {"option name": subtree, ...}}: choose the option with the highest value;
- {"chance": [(probability, subtree), ...]}: expected value of the branches.
Costs can be included in terminal payoffs, or with {"cost": c, "then": subtree}.
"""
import numbers


def rollback(node, path="root"):
    """Return (expected value, list of decisions taken on the optimal strategy)."""
    if isinstance(node, numbers.Real):          # includes numpy numbers
        return float(node), []
    if "cost" in node:
        value, plan = rollback(node["then"], path)
        return value - node["cost"], plan
    if "chance" in node:
        total_p = sum(p for p, _ in node["chance"])
        if abs(total_p - 1) > 1e-9:
            raise ValueError(f"probabilities at {path} sum to {total_p}, not 1")
        value, plan = 0.0, []
        for i, (p, sub) in enumerate(node["chance"]):
            v, sub_plan = rollback(sub, f"{path}/branch{i + 1}")
            value += p * v
            plan += sub_plan
        return value, plan
    if "decision" in node:
        options = {name: rollback(sub, f"{path}/{name}") for name, sub in node["decision"].items()}
        best = max(options, key=lambda k: options[k][0])
        return options[best][0], [f"{path}: {best}"] + options[best][1]
    raise ValueError(f"unknown node at {path}: {node!r}")
