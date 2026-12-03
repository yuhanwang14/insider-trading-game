"""The game when the market maker expects honest trading.

Under honest trading a flow of 0 carries no information, so a price depends only on
how many flows of +2 and of -2 have been seen.
"""

import math
from functools import cache


def honest_price(mu, ups, downs):
    """Price after ups flows of +2 and downs flows of -2."""
    informative = ups + downs
    high = mu / 2 * 0.5**informative if downs == 0 else 0.0
    low = mu / 2 * 0.5**informative if ups == 0 else 0.0
    absent = (1 - mu) * 0.25**informative
    return (high + absent / 2) / (high + low + absent)


def honest_values(mu):
    """Value functions of the high-value type against honest prices."""

    def after(ups, downs, flow):
        return ups + (flow == 2), downs + (flow == -2)

    @cache
    def order_then_buy(ups, downs, rounds_left, order):
        """Place the given order now and buy in every later round."""
        total = 0.0
        for noise in (1, -1):
            next_ups, next_downs = after(ups, downs, order + noise)
            total += 0.5 * order * (1 - honest_price(mu, next_ups, next_downs))
            if rounds_left > 1:
                total += 0.5 * order_then_buy(next_ups, next_downs, rounds_left - 1, 1)
        return total

    @cache
    def best_reply(ups, downs, rounds_left):
        """Trade optimally while the prices stay at their honest values."""
        if rounds_left == 0:
            return 0.0
        values = []
        for order in (1, -1):
            total = 0.0
            for noise in (1, -1):
                next_ups, next_downs = after(ups, downs, order + noise)
                total += 0.5 * order * (1 - honest_price(mu, next_ups, next_downs))
                total += 0.5 * best_reply(next_ups, next_downs, rounds_left - 1)
            values.append(total)
        return max(values)

    return order_then_buy, best_reply


def honest_profit(mu, rounds):
    """Profit of honest trading at honest prices."""
    order_then_buy, _ = honest_values(mu)
    return order_then_buy(0, 0, rounds, 1)


def best_reply_profit(mu, rounds):
    """Profit of the best reply to honest prices."""
    _, best_reply = honest_values(mu)
    return best_reply(0, 0, rounds)


def honest_profit_limit(mu, terms=200):
    """Honest profit as the number of rounds grows: 1/2 + 2 * sum over k >= 1 of (1 - P_k)."""
    return 0.5 + 2 * sum(1 - honest_price(mu, k, 0) for k in range(1, terms))


def largest_deviation_gain(mu, rounds):
    """Largest gain over all histories from selling once and buying afterwards.

    Honest trading is an equilibrium exactly when this gain is not positive. Also returns
    the history where it is largest, as (flows of +2, flows of -2, rounds left).
    """
    order_then_buy, _ = honest_values(mu)
    best_gain, best_history = -math.inf, None
    for played in range(rounds):
        rounds_left = rounds - played
        for ups in range(played + 1):
            for downs in range(played + 1 - ups):
                sell = order_then_buy(ups, downs, rounds_left, -1)
                gain = sell - order_then_buy(ups, downs, rounds_left, 1)
                if gain > best_gain:
                    best_gain, best_history = gain, (ups, downs, rounds_left)
    return best_gain, best_history


def critical_mu(rounds):
    """The value mu_T above which honest trading fails in the T-round game, if there is one."""
    low, high = 1e-9, 1 - 1e-9
    if largest_deviation_gain(high, rounds)[0] <= 0:
        return None
    for _ in range(60):
        middle = (low + high) / 2
        if largest_deviation_gain(middle, rounds)[0] > 0:
            high = middle
        else:
            low = middle
    return high


def first_failing_horizon(mu, longest=40):
    """Smallest number of rounds at which honest trading is not an equilibrium."""
    for rounds in range(1, longest + 1):
        if largest_deviation_gain(mu, rounds)[0] > 0:
            return rounds
    return None
