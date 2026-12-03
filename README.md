# Multi-Round Insider Trading in Call Auctions

Code for the coursework report *Multi-Round Insider Trading in Call Auctions* (MATH70141
Introduction to Game Theory, Imperial College London, autumn 2026).

A share is worth 0 or 1. With probability $\mu$ an insider who knows the value trades one unit in
each of $T$ rounds, and otherwise a replacement trader places random orders. A noise trader also
trades one unit per round. The market maker sees only the total order flow of a round and sets
the price to the expected value of the share. The honest order is to buy a share worth 1 and to
sell a share worth 0. The code finds when honest trading is an equilibrium and computes the
equilibria in which the insider bluffs by trading against its information.

In the baseline model the insider trades in every round. In the abstention model it may also
stay out of a round, and the replacement trader stays out with probability $\rho$.

## Setup

The project uses [uv](https://docs.astral.sh/uv/). Run the commands below from the repository
root. The first one creates the environment from `uv.lock`, so there is nothing to install by hand.

## Reproducing the results

| Result | Command |
| --- | --- |
| Honest prices at $\mu = 0.9$, the critical values $\mu_T$ for $T = 4, \dots, 20$ with the halving of the critical odds, and the first failing horizon $T^*(\mu)$ | `uv run -m scripts.honest_prices` |
| Horizon threshold at $\mu = 9/10$ in exact fractions, with the benchmark example and the tree at the history $(+2)$ | `uv run -m scripts.check_honest_threshold` |
| Deviation gains under honest prices as rational functions of $\mu$: the closed formulas, the polynomials behind $\mu_4$ and $\mu_5$, and the zeros $r^*_n$ | `uv run -m scripts.exact_gains` |
| Four-round equilibrium with mixing at $(+2)$: $\beta^*$, prices, profit, every one-shot deviation gain and the bound $\bar\mu$. Test that the last two rounds are honest | `uv run -m scripts.check_mixed_equilibrium` |
| Abstention in two rounds: exact profits under honest prices and the mixed equilibrium | `uv run -m scripts.check_abstention` |
| Table of computed equilibria, both panels, and the numbers quoted with it | `uv run -m scripts.tables` |
| Accuracy of the 67 stored equilibria: best-reply check and path-by-path enumeration | `uv run -m scripts.verify_equilibria` |
| Data behind the figures, written to `figures/` | `uv run -m scripts.figure_data` |

## Computing equilibria

`scripts/solve.py` computes an equilibrium from scratch and prints its profit, the expected
number of each order and the histories where the insider mixes.

```sh
uv run -m scripts.solve 0.9 4 5 6                        # baseline model, mu = 0.9, T = 4, 5, 6
uv run -m scripts.solve 0.9 2 3 4 --abstain --rho 1/3    # abstention model
uv run -m scripts.solve 0.9 4 --rho 1/3                  # same replacement trader, insider must trade
```

The folder `results/` holds the 67 equilibria used in the report, one file per game. The file
`base_mu0.9_T04.npz` is the baseline model with $\mu = 0.9$ and $T = 4$, and
`abstain_mu0.9_rho0.333_T04.npz` is the abstention model with $\rho = 1/3$. Each file contains the
parameters of the game and the strategy of the insider when the share is worth 1, with one row
per public history and one column per order. The following command recomputes all of them. It
takes about twenty minutes on a laptop, most of them for the eleven-round game.

```sh
sh scripts/solve_all.sh
```

## Layout

| Path | Contents |
| --- | --- |
| `insider/game.py` | the game tree: Bayesian prices in a forward pass, order values in a backward pass, best-reply check |
| `insider/solver.py` | equilibrium solver: Newton's method on the indifference conditions, followed while a fine on dishonest orders is lowered to zero |
| `insider/honest.py` | prices, profits and deviation gains when the market maker expects honest trading |
| `insider/store.py` | reading and writing `results/` |
| `scripts/` | one script per row of the table above, plus `solve.py` and `solve_all.sh` |
| `results/` | stored equilibria |

## AI statement

Claude, acting as an agent, helped me write this code. The code was then tidied up for
publication, which is why this repository has no earlier commit history.
