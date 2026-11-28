"""Steady-state formulas for M/M/1 and M/M/c queues (Poisson arrivals, exponential service)."""
from math import factorial

import pandas as pd


def mm1(arrival_rate, service_rate):
    """M/M/1 queue. Rates are per unit time (for example, customers per hour)."""
    rho = arrival_rate / service_rate
    if rho >= 1:
        raise ValueError("unstable queue: arrival rate must be below service rate")
    L = rho / (1 - rho)
    return {"utilisation": rho, "P(system empty)": 1 - rho, "L (in system)": L,
            "Lq (in queue)": rho * L, "W (time in system)": L / arrival_rate,
            "Wq (time in queue)": rho * L / arrival_rate, "P(wait)": rho}


def mmc(arrival_rate, service_rate, servers):
    """M/M/c queue (Erlang C). service_rate is per server."""
    c = int(servers)
    a = arrival_rate / service_rate              # offered load in Erlangs
    rho = a / c
    if rho >= 1:
        raise ValueError(f"unstable queue: need more than {a:.2f} servers")
    tail = a ** c / (factorial(c) * (1 - rho))
    p0 = 1 / (sum(a ** n / factorial(n) for n in range(c)) + tail)
    p_wait = tail * p0
    Lq = p_wait * rho / (1 - rho)
    Wq = Lq / arrival_rate
    return {"servers": c, "utilisation": rho, "P(system empty)": p0, "P(wait)": p_wait,
            "Lq (in queue)": Lq, "L (in system)": Lq + a, "Wq (time in queue)": Wq,
            "W (time in system)": Wq + 1 / service_rate}


def staffing_table(arrival_rate, service_rate, max_servers, server_cost=None, waiting_cost=None):
    """Performance for every stable number of servers, with total cost per unit time if costs are given.

    server_cost: cost per server per unit time; waiting_cost: cost per customer per unit time in the system.
    """
    rows = []
    for c in range(1, max_servers + 1):
        if arrival_rate / (service_rate * c) < 1:
            rows.append(mmc(arrival_rate, service_rate, c))
    table = pd.DataFrame(rows).set_index("servers")
    if server_cost is not None and waiting_cost is not None:
        table["total cost"] = table.index * server_cost + table["L (in system)"] * waiting_cost
    return table
