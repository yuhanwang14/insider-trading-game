"""Write the data behind the figures as tables in figures/.

Usage: uv run -m scripts.figure_data
"""

from pathlib import Path

import numpy as np

from insider import store
from insider.game import Game
from insider.honest import best_reply_profit, critical_mu, first_failing_horizon, honest_profit
from insider.solver import solve

FIGURES = Path(__file__).resolve().parents[1] / "figures"
MU = 0.9


def write_table(name, header, rows):
    lines = [" ".join(header)]
    lines += [" ".join(f"{value:.8f}" for value in row) for row in rows]
    (FIGURES / name).write_text("\n".join(lines) + "\n")


def thresholds():
    """Range of mu on which honest trading is an equilibrium, for each number of rounds."""
    rows = [[rounds, 1.0, 0.0] for rounds in (1, 2, 3)]
    for rounds in range(4, 13):
        mu = critical_mu(rounds)
        rows.append([rounds, mu, 1 - mu])
    write_table("threshold.dat", ["T", "honest", "bluff"], rows)


def margin(odds):
    return odds / (2 * (1 + odds))


def two_honest_rounds(odds):
    return 0.75 * margin(odds) + margin(odds / 2) + 0.25 * margin(odds / 4)


def sell_minus_buy(beta, odds=(1 - MU) / MU):
    """Twice the gain from selling instead of buying at (+2) in the four-round game
    when the market maker expects a sale there with probability beta."""
    odds_down, odds_up = odds / (2 * beta), odds / (2 * (1 - beta))
    sale = two_honest_rounds(odds_down) - margin(odds_down)
    return sale - two_honest_rounds(odds_up) - margin(odds_up) - 2 * margin(odds)


def indifference_curve():
    rows = [[beta, sell_minus_buy(beta)] for beta in np.linspace(0.002, 0.12, 119)]
    write_table("d_beta.dat", ["beta", "D"], rows)


def four_rounds_by_mu():
    """The four-round equilibrium on a grid of mu."""
    rows = []
    for mu in np.round(np.arange(0.70, 0.9951, 0.005), 4):
        game, strategy = Game(mu, 4), solve(mu, 4)
        assert max(game.deviation_gains(strategy)) < 1e-9
        prices, _ = game.prices(strategy)
        sell_at_start, sell_after_up = strategy[game.row(()), -1], strategy[game.row((2,)), -1]
        price_up_down = prices[2][game.position((2, -2))]
        rows.append([mu, sell_at_start, sell_after_up, price_up_down, game.profit(strategy)])
    header = ["mu", "sellstart", "sellafterup", "priceupdown", "value"]
    write_table("four_rounds_by_mu.dat", header, rows)


def profits_by_rounds():
    rows = []
    for rounds in range(1, 12):
        # For T <= 2 honest trading is the only equilibrium.
        honest = equilibrium = honest_profit(MU, rounds)
        if rounds >= 3:
            game, strategy = store.load(MU, rounds)
            equilibrium = game.profit(strategy)
        rows.append([rounds, honest, equilibrium, best_reply_profit(MU, rounds)])
    write_table("profit_by_T.dat", ["T", "honest", "equilibrium", "bestreply"], rows)


def sales_by_mu():
    """Expected trades against information in the stored baseline equilibria."""
    baseline = [(game, strategy) for game, strategy in store.stored() if not game.abstain]
    for mu in (0.3, 0.5, 0.7, 0.9, 0.95, 0.99):
        first_failure = first_failing_horizon(mu)
        rows = [[rounds, 0.0] for rounds in range(3, first_failure)]
        for game, strategy in baseline:
            if game.mu == mu and game.rounds >= first_failure:
                rows.append([game.rounds, game.expected_orders(strategy)["sell"]])
        label = f"{mu:g}".replace(".", "")
        write_table(f"reverse_mu{label}.dat", ["T", "sells"], rows)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    thresholds()
    indifference_curve()
    four_rounds_by_mu()
    profits_by_rounds()
    sales_by_mu()
    print(f"wrote {len(list(FIGURES.glob('*.dat')))} tables to {FIGURES}")
