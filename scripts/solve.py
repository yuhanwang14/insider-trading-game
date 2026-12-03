"""Compute equilibria with the continuation solver.

Usage:
    uv run -m scripts.solve 0.9 4 5 6                        baseline model, T = 4, 5, 6
    uv run -m scripts.solve 0.9 2 3 4 --abstain --rho 1/3    abstention model
    uv run -m scripts.solve 0.9 4 --rho 1/3                  insider must trade

With --save the strategies are written to results/.
"""

import argparse
import time
from fractions import Fraction

import numpy as np

from insider import store
from insider.game import Game, show
from insider.solver import solve


def number(text):
    return float(Fraction(text))


def report(game, strategy, seconds, rows=8):
    best_reply_gain, one_step_gain = game.deviation_gains(strategy)
    orders = game.expected_orders(strategy)
    print(f"{game.name}: profit {game.profit(strategy):.6f}, {seconds:.1f} s")
    print("    orders per game: " + ", ".join(f"{name} {n:.4f}" for name, n in orders.items()))
    print(f"    best-reply gain {best_reply_gain:.1e}, largest one-step gain {one_step_gain:.1e}")
    # Histories that the high type reaches and where it does not buy for sure.
    _, reach = game.prices(strategy)
    mixing = []
    for length, sigma in enumerate(game.by_round(strategy)):
        for position in np.flatnonzero((reach[length] > 1e-9) & (sigma[:, 0] < 1 - 1e-9)):
            history = game.history(int(position), length)
            mixing.append((reach[length][position], history, sigma[position]))
    mixing.sort(key=lambda entry: -entry[0])
    for chance, history, sigma in mixing[:rows]:
        mix = ", ".join(f"{name} {p:.4f}" for name, p in zip(game.order_names, sigma))
        print(f"    at {show(history):<20} reached with probability {chance:.4f}: {mix}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute equilibria of the insider trading game.")
    parser.add_argument("mu", type=number, help="probability that the insider is present")
    parser.add_argument("rounds", type=int, nargs="+", help="numbers of rounds T")
    parser.add_argument("--abstain", action="store_true", help="the insider may abstain")
    parser.add_argument(
        "--rho", type=number, default=0.0, help="probability that the replacement trader abstains"
    )
    parser.add_argument("--save", action="store_true", help="store the strategies in results/")
    parser.add_argument("--verbose", action="store_true", help="print every step of the fine")
    options = parser.parse_args()

    model = {"abstain": options.abstain, "rho": options.rho}
    for rounds in options.rounds:
        started = time.time()
        strategy = solve(options.mu, rounds, verbose=options.verbose, **model)
        game = Game(options.mu, rounds, **model)
        report(game, strategy, time.time() - started)
        if options.save:
            store.save(game, strategy)
