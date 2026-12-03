"""The four-round equilibrium in which the insider mixes at one history.

The high-value type sells with probability beta after a first-round flow of +2 and buys
at every other history, and the low-value type is the mirror image. The script finds
beta from the indifference condition, computes the Bayesian prices by enumerating every
public history, and reports the gain from each one-shot deviation. It also tests the
statement that no equilibrium has a trade against information in the last two rounds.

Usage: uv run -m scripts.check_mixed_equilibrium
"""

import itertools
import random

FLOWS = (2, 0, -2)


def histories_before(rounds):
    """Every public history at which an order is placed in the first rounds of a game."""
    return [h for length in range(rounds) for h in itertools.product(FLOWS, repeat=length)]


def evaluate(rounds, mu, sell_high, buy_low):
    """Prices and values when the high-value type sells with probability sell_high[history]
    and the low-value type buys with probability buy_low[history] (zero where not listed).

    Returns the price after every history, the value of following the strategy for the
    high-value type, and its value of buying and of selling once at every history.
    """
    histories = histories_before(rounds)
    weights = {(): (mu / 2, mu / 2, 1 - mu)}
    price = {}
    for history in histories:
        high, low, absent = weights[history]
        sell, buy = sell_high.get(history, 0.0), buy_low.get(history, 0.0)
        likelihood = {
            2: ((1 - sell) / 2, buy / 2, 0.25),
            0: (0.5, 0.5, 0.5),
            -2: (sell / 2, (1 - buy) / 2, 0.25),
        }
        for flow in FLOWS:
            in_high, in_low, in_absent = likelihood[flow]
            new = (high * in_high, low * in_low, absent * in_absent)
            weights[history + (flow,)] = new
            price[history + (flow,)] = (new[0] + new[2] / 2) / sum(new)
    value, orders = {}, {}
    for history in sorted(histories, key=len, reverse=True):
        after = {flow: history + (flow,) for flow in FLOWS}
        later = {flow: value.get(after[flow], 0.0) for flow in FLOWS}
        buying = sum(0.5 * (1 - price[after[flow]] + later[flow]) for flow in (2, 0))
        selling = sum(0.5 * (price[after[flow]] - 1 + later[flow]) for flow in (0, -2))
        sell = sell_high.get(history, 0.0)
        value[history] = (1 - sell) * buying + sell * selling
        orders[history] = (buying, selling)
    return price, value, orders


def four_rounds(mu, beta):
    return evaluate(4, mu, {(2,): beta}, {(-2,): beta})


def selling_gain(mu, beta, history):
    buying, selling = four_rounds(mu, beta)[2][history]
    return selling - buying


def bisect(function, low, high, steps=200):
    """Zero of a function that changes sign between low and high."""
    sign_low = function(low) > 0
    for _ in range(steps):
        middle = (low + high) / 2
        if (function(middle) > 0) == sign_low:
            low = middle
        else:
            high = middle
    return (low + high) / 2


def mixing_probability(mu):
    return bisect(lambda beta: selling_gain(mu, beta, (2,)), 1e-12, 0.5)


def gain_at_start(mu):
    return selling_gain(mu, mixing_probability(mu), ())


def last_two_rounds_test(trials=3000, seed=1):
    """Largest gain from a sale in the round before last over random earlier behaviour."""
    generator = random.Random(seed)
    largest = float("-inf")
    for _ in range(trials):
        rounds = generator.choice((2, 3, 4, 5))
        mu = generator.uniform(0.02, 0.98)
        earlier = histories_before(rounds - 1)
        sell_high = {h: generator.choice((0.0, generator.random(), 1.0)) for h in earlier}
        buy_low = {h: generator.choice((0.0, generator.random(), 1.0)) for h in earlier}
        orders = evaluate(rounds, mu, sell_high, buy_low)[2]
        for history in itertools.product(FLOWS, repeat=rounds - 2):
            buying, selling = orders[history]
            largest = max(largest, selling - buying)
    return largest


if __name__ == "__main__":
    mu = 0.9
    low, high = (2 * selling_gain(mu, beta, (2,)) for beta in (0.040, 0.041))
    print(f"2 * (sell - buy) at (+2): {low:.8f} at beta = 0.040, {high:.8f} at beta = 0.041")
    beta = mixing_probability(mu)
    price, value, orders = four_rounds(mu, beta)
    print(
        f"mu = 0.9: beta* = {beta:.8f}, price after (+2, -2) = {price[(2, -2)]:.6f}, "
        f"profit = {value[()]:.10f}, trades against information = {beta / 2:.4f}"
    )
    gains = {history: selling - buying for history, (buying, selling) in orders.items()}
    for history in ((), (2,), (0,), (-2,)):
        print(
            f"  history {history!s:<6} gain from selling instead of buying: {gains[history]:+.6f}"
        )
    late = max(gain for history, gain in gains.items() if len(history) >= 2)
    print(f"  largest gain at the 36 histories of rounds 3 and 4: {late:+.6f}")

    upper = bisect(gain_at_start, 0.75, 0.99)
    print(f"the gain at the empty history vanishes at mu = {upper:.6f}")
    print("    mu    beta*    gain at empty history   at (0)     at (-2)")
    for mu in (0.71, 0.75, 0.80, 0.85, 0.90, upper):
        beta = mixing_probability(mu)
        start, zero, down = (selling_gain(mu, beta, history) for history in ((), (0,), (-2,)))
        print(f"  {mu:.4f}  {beta:.5f}  {start:+.5f}                {zero:+.5f}   {down:+.5f}")

    largest = last_two_rounds_test()
    print(f"round before last, random earlier behaviour: largest gain from a sale = {largest:+.6f}")
