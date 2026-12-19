<div align="center">

# Decision Science Toolkit

**Classic decision-science methods in small, readable Python, with six worked business cases you can open in Colab.**

AHP · TOPSIS · Decision criteria and EVPI · Decision trees · Queueing · Transportation and assignment · Monte Carlo

[![check](https://github.com/vijayphd/decision-science-toolkit/actions/workflows/check.yml/badge.svg)](https://github.com/vijayphd/decision-science-toolkit/actions/workflows/check.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

<table>
  <tr>
    <td width="50%" align="center"><a href="notebooks/01-ahp-supplier-selection.ipynb"><img src="docs/gallery/ahp-sensitivity.png" alt="AHP ranking sensitivity to criterion weights"></a><br><sub><b>When does the AHP choice flip?</b></sub></td>
    <td width="50%" align="center"><a href="notebooks/04-queueing-bank-counters.ipynb"><img src="docs/gallery/queueing-cost.png" alt="Teller cost, waiting cost and total cost by number of counters"></a><br><sub><b>How many bank counters to open</b></sub></td>
  </tr>
  <tr>
    <td align="center"><a href="notebooks/06-monte-carlo-project-npv.ipynb"><img src="docs/gallery/npv-distribution.png" alt="Distribution of simulated project NPV"></a><br><sub><b>The chance a project loses money</b></sub></td>
    <td align="center"><a href="notebooks/06-monte-carlo-project-npv.ipynb"><img src="docs/gallery/tornado.png" alt="Tornado chart of NPV sensitivity"></a><br><sub><b>Which uncertainty matters most</b></sub></td>
  </tr>
</table>

## Why this exists

Decision science is usually taught with hand calculations and spreadsheets, then abandoned in practice because the tools feel heavy. This toolkit keeps each method in a few dozen lines of plain Python you can read in class, tests every function against textbook values, and pairs it with a worked case that ends in a decision and a sensitivity analysis.

## The worked cases

| # | Case | Decision | Methods | Open |
|---|---|---|---|---|
| 01 | [**AHP: choosing a supplier**](notebooks/01-ahp-supplier-selection.ipynb) | Which fabric supplier, when quality, price, delivery and payment terms compete? | Pairwise comparisons, consistency ratio, sensitivity | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijayphd/decision-science-toolkit/blob/main/notebooks/01-ahp-supplier-selection.ipynb) |
| 02 | [**TOPSIS: warehouse location**](notebooks/02-topsis-site-selection.ipynb) | Which of five South Indian cities should host a fulfilment centre? | Vector normalisation, ideal and anti-ideal, weight simulation | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijayphd/decision-science-toolkit/blob/main/notebooks/02-topsis-site-selection.ipynb) |
| 03 | [**Decisions under uncertainty**](notebooks/03-decisions-under-uncertainty.ipynb) | Large, medium or no plant, and is a market survey worth ₹4 lakh? | Maximax, maximin, Hurwicz, Laplace, regret, EMV, EVPI, EVSI, decision tree | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijayphd/decision-science-toolkit/blob/main/notebooks/03-decisions-under-uncertainty.ipynb) |
| 04 | [**Queueing: bank counters**](notebooks/04-queueing-bank-counters.ipynb) | How many counters should a branch open at peak? | M/M/1, M/M/c (Erlang C), cost trade-off, simulation check | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijayphd/decision-science-toolkit/blob/main/notebooks/04-queueing-bank-counters.ipynb) |
| 05 | [**Transportation and assignment**](notebooks/05-transportation-and-assignment.ipynb) | Least-cost cement shipping, and the best analyst-project assignment | LP (HiGHS), unbalanced problems, Hungarian method, greedy vs optimal | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijayphd/decision-science-toolkit/blob/main/notebooks/05-transportation-and-assignment.ipynb) |
| 06 | [**Monte Carlo NPV**](notebooks/06-monte-carlo-project-npv.ipynb) | What is the chance a ₹12 crore solar project loses money? | Triangular inputs, NPV distribution, tornado chart | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vijayphd/decision-science-toolkit/blob/main/notebooks/06-monte-carlo-project-npv.ipynb) |

Every notebook is saved with its outputs, so you can read it on GitHub without running anything.

## Use the functions

```bash
pip install git+https://github.com/vijayphd/decision-science-toolkit.git
```

```python
import pandas as pd
import dstoolkit as ds

# AHP weights and consistency ratio from a pairwise comparison matrix
ds.ahp([[1, 3, 5], [1/3, 1, 2], [1/5, 1/2, 1]], ["quality", "price", "delivery"])

# TOPSIS ranking with benefit (True) and cost (False) criteria
sites = pd.DataFrame({"rent": [24, 18, 15], "labour": [8, 6, 5]}, index=["Hosur", "Coimbatore", "Madurai"])
ds.topsis(sites, weights=[0.5, 0.5], benefit=[False, True])

# Queue performance with 6 servers: 54 arrivals/hour, 12 services/hour per server
ds.mmc(arrival_rate=54, service_rate=12, servers=6)

# Roll back a decision tree
tree = {"decision": {"launch": {"cost": 50, "then": {"chance": [(0.6, 200), (0.4, 0)]}}, "wait": 0}}
ds.rollback(tree)          # (70.0, ['root: launch'])
```

| Function | What it does |
|---|---|
| `ahp(matrix, labels)` | Principal-eigenvector weights, λmax, CI and CR (Saaty's random index) |
| `topsis(data, weights, benefit)` | Closeness to the ideal solution and rank |
| `decision_criteria(payoffs, alpha, probabilities)` | Maximax, maximin, Hurwicz, Laplace, minimax regret and EMV, with the choice under each |
| `evpi(payoffs, probabilities)` | Expected value of perfect information |
| `rollback(tree)` | Expected value and optimal strategy for a decision tree of decision, chance and cost nodes |
| `mm1(λ, μ)`, `mmc(λ, μ, c)` | Steady-state queue measures (utilisation, P(wait), Lq, L, Wq, W) |
| `staffing_table(λ, μ, max_servers, server_cost, waiting_cost)` | Performance and total cost for every stable number of servers |
| `transportation(costs, supply, demand)` | Least-cost plan, adding a dummy row or column when unbalanced |
| `assignment(costs, maximise=False)` | Optimal one-to-one assignment (Hungarian method) |

Linear programming beyond transportation is covered with SciPy directly in the [linear programming lab](https://github.com/vijayphd/analytics-labs/blob/main/labs/decision-science/linear-programming/linear-programming.ipynb) of analytics-labs.

## Tested against textbook values

`tests/test_toolkit.py` checks, among others: AHP weights of a perfectly consistent matrix and CR = 0; a dominant TOPSIS alternative with closeness 1; M/M/1 with λ = 4, μ = 5 giving L = 4, Lq = 3.2, W = 1, Wq = 0.8; Erlang C with two servers giving P₀ = Lq = P(wait) = 1/3; EVPI for a three-alternative payoff table; and a known assignment optimum.

```bash
python -m pytest            # or: python tests/test_toolkit.py
```

## For instructors

- Each case fits a 60 to 90 minute session. The functions are short enough to read aloud and compare with the hand method.
- Ask students to break a function on purpose (for example, an inconsistent AHP matrix, or λ ≥ cμ) and read the error message.
- The theory is in the free textbook [Decision Science](https://decision-science.yuvijen.com/) at yuvijen.com.

## Related

- [analytics-labs](https://github.com/vijayphd/analytics-labs): 26 analytics labs in Python and R, including linear programming and inventory simulation
- [teaching-datasets](https://github.com/vijayphd/teaching-datasets): synthetic datasets with known stories

## License

[MIT](LICENSE). Figures in the cases are illustrative.

---

<sub>Made by [Dr. Vijayakumar P](https://vijayphd.com) · Ph.D. (Management), MBA, UGC JRF · free open textbooks at [yuvijen.com](https://yuvijen.com) · [YouTube](https://www.youtube.com/@profvijayphd) · [LinkedIn](https://www.linkedin.com/in/vijaymbaphd)</sub>
