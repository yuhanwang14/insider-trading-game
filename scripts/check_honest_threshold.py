"""The horizon threshold at mu = 9/10 in exact fractions.

Enumerates every public history of the games with up to four rounds under honest
prices and reports the largest gain from one sale. Also prints the tree of the
four-round game at the history (+2), where the bluff pays.

Usage: uv run -m scripts.check_honest_threshold
"""

from fractions import Fraction
from functools import cache
from itertools import product

MU = Fraction(9, 10)
FLOWS = (-2, 0, 2)


@cache
def honest_price(history):
    ups, downs = history.count(2), history.count(-2)
    # Likelihoods relative to the state without an insider.
    high = MU * 2**ups / 2 if downs == 0 else 0
    low = MU * 2**downs / 2 if ups == 0 else 0
    absent = 1 - MU
    return (high + absent / 2) / (high + low + absent)


@cache
def order_then_buy(history, rounds_left, order):
    """Profit of the high-value type from the order now and a purchase in every later round."""
    value = Fraction(0)
    for noise in (-1, 1):
        after = history + (order + noise,)
        profit = order * (1 - honest_price(after))
        if rounds_left > 1:
            profit += order_then_buy(after, rounds_left - 1, 1)
        value += profit / 2
    return value


def selling_gain(history, rounds_left):
    return order_then_buy(history, rounds_left, -1) - order_then_buy(history, rounds_left, 1)


if __name__ == "__main__":
    for rounds in range(1, 5):
        gain, history = max(
            (selling_gain(history, rounds - played), history)
            for played in range(rounds)
            for history in product(FLOWS, repeat=played)
        )
        print(f"T = {rounds}: largest gain {gain} ({float(gain):.9f}) at {history}")

    margins = ", ".join(str(1 - honest_price((2,) * ups)) for ups in range(1, 5))
    print(f"margins 1 - price after 1, 2, 3, 4 flows of +2: {margins}")
    print(f"two purchases after (+2, +2) earn {order_then_buy((2, 2), 2, 1)}")

    print("T = 4, history (+2), three rounds left")
    for order, name in ((1, "buy"), (-1, "sell")):
        print(f"  {name}: worth {float(order_then_buy((2,), 3, order)):.3f}")
        for noise in (1, -1):
            after = (2, order + noise)
            flow = f"{order + noise:+d}" if order + noise else "0"
            price = float(honest_price(after))
            now = float(order * (1 - honest_price(after)))
            later = float(order_then_buy(after, 2, 1))
            print(
                f"    flow {flow}: price {price:.3f}, "
                f"profit now {now:+.3f}, last two rounds {later:+.3f}"
            )
