"""Accuracy of the stored equilibria.

Every stored strategy is compared with a best reply to its own prices. The smaller games
are also enumerated path by path, which rebuilds the prices and the profit without the
recursions of insider/game.py.

Usage: uv run -m scripts.verify_equilibria
"""

from itertools import product

import numpy as np

from insider import store

LARGEST_ENUMERATION = 20_000


def number_of_paths(game):
    return 2 * (2 * len(game.orders)) ** game.rounds


def enumerate_paths(game, strategy):
    """Prices and profit of the high type from a list of every path of the game.

    A path fixes the value of the share, the orders of the insider or of the replacement
    trader, and the orders of the noise trader.
    """
    flows, orders = len(game.flows), [int(order) for order in game.orders]
    sigma = game.by_round(strategy)
    replacement = {1: (1 - game.rho) / 2, 0: game.rho, -1: (1 - game.rho) / 2}
    weight = [np.zeros((flows ** (length + 1), 2)) for length in range(game.rounds)]
    high_paths = []
    for value in (1, 0):
        for choices in product(range(len(orders)), repeat=game.rounds):
            for noise in product((1, -1), repeat=game.rounds):
                position, positions = 0, []
                present, absent = game.mu / 2, (1 - game.mu) / 2
                for length, (choice, shock) in enumerate(zip(choices, noise)):
                    # The low-value type plays the mirror image of the high-value type.
                    if value == 1:
                        chances = sigma[length][position]
                    else:
                        chances = sigma[length][flows**length - 1 - position][::-1]
                    present *= chances[choice] * 0.5
                    absent *= replacement[orders[choice]] * 0.5
                    position = position * flows + game.flows.index(orders[choice] + shock)
                    positions.append(position)
                for length, position in enumerate(positions):
                    weight[length][position, value] += present + absent
                if value == 1 and present > 0:
                    path_orders = [orders[choice] for choice in choices]
                    high_paths.append((present / (game.mu / 2), positions, path_orders))
    prices = [w[:, 1] / w.sum(1) for w in weight]
    profit = sum(
        chance * sum(order * (1 - prices[t][positions[t]]) for t, order in enumerate(path_orders))
        for chance, positions, path_orders in high_paths
    )
    return prices, profit


if __name__ == "__main__":
    print(f"{'game':28s} {'profit':12s}   best-reply gain  one-step gain  by enumeration")
    largest = 0.0
    games = store.stored()
    for game, strategy in games:
        assert strategy.shape == (game.histories, len(game.orders))
        assert strategy.min() >= 0 and np.abs(strategy.sum(1) - 1).max() < 1e-12
        profit = game.profit(strategy)
        best_reply_gain, one_step_gain = game.deviation_gains(strategy)
        largest = max(largest, best_reply_gain, one_step_gain)
        line = f"{game.name:28s} {profit:.10f}   {best_reply_gain:15.1e}  {one_step_gain:13.1e}"
        if number_of_paths(game) <= LARGEST_ENUMERATION:
            prices, enumerated = enumerate_paths(game, strategy)
            recursion = game.prices(strategy)[0][1:]
            difference = max(np.abs(p - q).max() for p, q in zip(prices, recursion))
            line += f"  {enumerated:.10f}, prices within {difference:.1e}"
        print(line)
    print(f"{len(games)} games, largest gain of either kind {largest:.1e}")
