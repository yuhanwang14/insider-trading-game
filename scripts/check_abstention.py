"""Abstention in the two-round game at mu = 9/10 and rho = 1/3.

Under honest prices, abstaining in round 1 and buying in round 2 earns more than buying
twice, so honest trading is not an equilibrium. In the equilibrium both types abstain in
round 1 with a small probability. The script computes both by direct enumeration and
compares the equilibrium with the one found by the continuation solver.

Usage: uv run -m scripts.check_abstention
"""

from fractions import Fraction

from insider import store

FLOWS = (2, 1, 0, -1, -2)
HALF = Fraction(1, 2)


def flow_chances(order_chances):
    """Distribution of the flow when the noise trader adds +1 or -1 to the order."""
    chances = dict.fromkeys(FLOWS, 0)
    for order, chance in order_chances.items():
        for noise in (1, -1):
            chances[order + noise] += chance * HALF
    return chances


def evaluate(mu, rho, abstention):
    """The two-round game in which both types abstain in round 1 with the given probability
    and place the honest order otherwise.

    Returns the price after a history and the value to the high-value type of an order
    at a history, followed by a purchase in round 2.
    """
    absent = flow_chances({1: (1 - rho) / 2, 0: rho, -1: (1 - rho) / 2})
    rounds = (
        {
            "H": flow_chances({1: 1 - abstention, 0: abstention}),
            "L": flow_chances({-1: 1 - abstention, 0: abstention}),
            "N": absent,
        },
        {"H": flow_chances({1: 1}), "L": flow_chances({-1: 1}), "N": absent},
    )

    def price(history):
        weights = {"H": mu / 2, "L": mu / 2, "N": 1 - mu}
        for chances, flow in zip(rounds, history):
            for state in weights:
                weights[state] *= chances[state][flow]
        return (weights["H"] + weights["N"] / 2) / sum(weights.values())

    def value(history, order):
        total = 0
        for noise in (1, -1):
            after = history + (order + noise,)
            total += order * (1 - price(after)) * HALF
            if len(after) < 2:
                total += value(after, 1) * HALF
        return total

    return price, value


def abstention_gain(mu, rho, abstention):
    """Gain from abstaining instead of buying in round 1."""
    _, value = evaluate(mu, rho, abstention)
    return value((), 0) - value((), 1)


if __name__ == "__main__":
    mu, rho = Fraction(9, 10), Fraction(1, 3)
    price, value = evaluate(mu, rho, 0)
    margins = [1 - price(history) for history in ((2,), (2, 2), (2, 0), (0, 2))]
    print("honest prices: 1 - price after (+2), (+2, +2), (+2, 0), (0, +2) =", *margins)
    print(f"  buying in both rounds earns {value((), 1)} = {float(value((), 1)):.6f}")
    print(f"  abstaining and then buying earns {value((), 0)}")

    mu, rho = float(mu), float(rho)
    low, high = 1e-12, 0.5
    for _ in range(200):
        middle = (low + high) / 2
        if abstention_gain(mu, rho, middle) > 0:
            low = middle
        else:
            high = middle
    abstention = (low + high) / 2
    price, value = evaluate(mu, rho, abstention)
    print(f"equilibrium: both types abstain in round 1 with probability {abstention:.6f}")
    print(f"  profit {value((), 1):.6f}")
    print(f"  round 1: gain from selling instead of buying {value((), -1) - value((), 1):+.6f}")
    for flow in FLOWS:
        abstain, sell = (value((flow,), order) - value((flow,), 1) for order in (0, -1))
        print(f"  round 2 after {flow:2d}: abstaining gains {abstain:+.6f}, selling {sell:+.6f}")

    game, strategy = store.load(mu, 2, abstain=True, rho=rho)
    profit = game.profit(strategy)
    print(f"continuation solver: abstention probability {strategy[0, 1]:.6f}, profit {profit:.6f}")
