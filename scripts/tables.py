"""The table of computed equilibria at mu = 0.9 and the numbers quoted with it.

All values are per game and for the high-value type.

Usage: uv run -m scripts.tables
"""

import numpy as np

from insider import store
from insider.game import Game, show
from insider.honest import (
    best_reply_profit,
    first_failing_horizon,
    honest_profit,
    honest_profit_limit,
)
from insider.solver import solve

MU, RHO = 0.9, 1 / 3


def baseline():
    print("(a) Baseline model, mu = 0.9")
    print("   T   honest profit   best reply to honest prices   equilibrium profit   sales")
    for rounds in range(1, 12):
        honest, best_reply = honest_profit(MU, rounds), best_reply_profit(MU, rounds)
        # For T <= 2 honest trading is the only equilibrium.
        profit, sales = honest, 0.0
        if rounds >= 3:
            game, strategy = store.load(MU, rounds)
            profit, sales = game.profit(strategy), game.expected_orders(strategy)["sell"]
        print(f"  {rounds:2d}   {honest:13.4f}   {best_reply:27.4f}   {profit:18.4f}   {sales:.3f}")
    print(f"  honest profit as T grows without bound: {honest_profit_limit(MU):.4f}")


def sales_by_abstention(game, strategy):
    """Expected sales of the high type before and after its first abstention.

    On the high type's own path a flow is odd exactly when it has abstained.
    """
    _, reach = game.prices(strategy)
    odd = np.array([flow % 2 == 1 for flow in game.flows])
    abstained = np.zeros(1, dtype=bool)
    before = after = 0.0
    for weight, sigma in zip(reach, game.by_round(strategy)):
        sales = weight * sigma[:, -1]
        before += sales[~abstained].sum()
        after += sales[abstained].sum()
        abstained = (abstained[:, None] | odd).ravel()
    return before, after


def abstention():
    print("(b) Abstention model, mu = 0.9, rho = 1/3")
    print("   T   abstentions    sales   before an abstention   after one   sales if it must trade")
    for rounds in range(2, 8):
        game, strategy = store.load(MU, rounds, abstain=True, rho=RHO)
        orders = game.expected_orders(strategy)
        before, after = sales_by_abstention(game, strategy)
        # The same replacement trader against an insider that cannot abstain.
        must_trade, forced = Game(MU, rounds, rho=RHO), solve(MU, rounds, rho=RHO)
        assert max(must_trade.deviation_gains(forced)) < 1e-9
        forced_sales = must_trade.expected_orders(forced)["sell"]
        print(
            f"  {rounds:2d}   {orders['abstain']:11.3f}   {orders['sell']:.4f}   {before:20.4f}"
            f"   {after:9.4f}   {forced_sales:.4f}"
        )


def six_rounds():
    game, strategy = store.load(MU, 6)
    prices, _ = game.prices(strategy)
    values = (strategy * game.order_values(strategy)).sum(1)
    sell_at_start, sell_after_up = strategy[game.row(()), -1], strategy[game.row((2,)), -1]
    print("Six rounds, mu = 0.9")
    print(f"  the high type sells with probability {sell_at_start:.4f} in round 1")
    print(f"  and with probability {sell_after_up:.4f} at (+2)")
    for flow in game.flows:
        price, value = prices[1][game.position((flow,))], values[game.row((flow,))]
        print(f"  after {show((flow,)):<4}: price {price:.4f}, last five rounds worth {value:.4f}")


def first_bluffs():
    print("Smallest T with trades against information in the stored baseline equilibria")
    bluffing = {}
    for game, strategy in store.stored():
        if not game.abstain and game.expected_orders(strategy)["sell"] > 1e-9:
            bluffing.setdefault(game.mu, []).append(game.rounds)
    for mu, rounds in sorted(bluffing.items()):
        fails = first_failing_horizon(mu)
        print(f"  mu = {mu:g}: T = {min(rounds)} (honest trading first fails at T = {fails})")


if __name__ == "__main__":
    baseline()
    abstention()
    six_rounds()
    first_bluffs()
