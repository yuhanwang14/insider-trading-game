"""Deviation gains under honest prices as exact rational functions of mu.

The gain of the high-value type from one sale followed by purchases, relative to
purchases only, is computed directly from the honest prices and compared with the
closed formulas for up, neutral and down histories. The script also prints the sign of
every gain for T <= 4, the polynomials behind mu_4 and mu_5, and the zeros r*_n of the
gain at an up history.

Usage: uv run -m scripts.exact_gains
"""

from functools import cache

import sympy as sp

mu = sp.symbols("mu", positive=True)
HALF = sp.Rational(1, 2)


def honest_price(ups, downs):
    informative = ups + downs
    high = mu / 2 * HALF**informative if downs == 0 else 0
    low = mu / 2 * HALF**informative if ups == 0 else 0
    absent = (1 - mu) * sp.Rational(1, 4) ** informative
    return sp.cancel((high + absent / 2) / (high + low + absent))


@cache
def order_then_buy(ups, downs, rounds_left, order):
    """Profit from the given order now and a purchase in every later round."""
    total = 0
    for noise in (1, -1):
        flow = order + noise
        next_ups, next_downs = ups + (flow == 2), downs + (flow == -2)
        total += HALF * order * (1 - honest_price(next_ups, next_downs))
        if rounds_left > 1:
            total += HALF * order_then_buy(next_ups, next_downs, rounds_left - 1, 1)
    return sp.cancel(total)


def direct_gain(ups, downs, rounds_left):
    sell = order_then_buy(ups, downs, rounds_left, -1)
    return sp.cancel(sell - order_then_buy(ups, downs, rounds_left, 1))


def roots_in_unit_interval(gain):
    numerator = sp.Poly(sp.fraction(sp.cancel(gain))[0], mu)
    return [root for root in sp.real_roots(numerator) if 0 < root < 1]


def odds(flows):
    """Odds of the absent insider against the informed type after that many flows of one sign."""
    return (1 - mu) / (mu * 2 ** (flows - 1))


def margin(r):
    return r / (2 * (1 + r))


@cache
def buy_up(rounds, r):
    """C_n(r): buy in every remaining round after flows of +2 only."""
    if rounds == 0:
        return sp.Integer(0)
    after_up = margin(r / 2) + buy_up(rounds - 1, r / 2)
    after_zero = margin(r) + buy_up(rounds - 1, r)
    return sp.cancel(HALF * after_up + HALF * after_zero)


@cache
def buy_down(rounds, r):
    """B_n(r): buy in every remaining round after flows of -2 only."""
    if rounds == 0:
        return sp.Integer(0)
    return sp.cancel(sp.Rational(rounds, 4) + HALF * (1 - margin(r) + buy_down(rounds - 1, r)))


def gain_up(rounds, r):
    forgone = 2 * margin(r) + margin(r / 2) + buy_up(rounds - 1, r / 2)
    return HALF * (sp.Rational(rounds - 2, 2) - forgone)


def gain_neutral(rounds):
    return HALF * (buy_down(rounds - 1, odds(1)) - buy_up(rounds - 1, odds(1))) - 1


def gain_down(rounds, r):
    kept = buy_down(rounds - 1, r / 2) + 2 * margin(r) + margin(r / 2)
    return HALF * (kept - 3) - sp.Rational(rounds, 4)


def formula_gain(ups, downs, rounds_left):
    if ups and downs:
        return sp.Integer(-1)
    if ups:
        return gain_up(rounds_left, odds(ups))
    if downs:
        return gain_down(rounds_left, odds(downs))
    return gain_neutral(rounds_left)


def zero_of_gain_up(rounds):
    """The odds r*_n below which a bluff with that many rounds left pays at an up history."""
    r = sp.symbols("r", positive=True)
    return sp.nsolve(gain_up(rounds, r), r, 2 ** (rounds / 2 - 1.5))


def histories(rounds):
    """Every kind of history of a game, as (flows of +2, flows of -2, rounds left)."""
    for played in range(rounds):
        for ups in range(played + 1):
            for downs in range(played + 1 - ups):
                yield ups, downs, rounds - played


if __name__ == "__main__":
    for rounds in (1, 2, 3, 4):
        print(f"T = {rounds}")
        for ups, downs, rounds_left in histories(rounds):
            gain = direct_gain(ups, downs, rounds_left)
            roots = roots_in_unit_interval(gain)
            if not roots and gain.subs(mu, HALF) < 0:
                sign = "negative on (0, 1)"
            else:
                sign = f"changes sign at {[sp.N(root, 12) for root in roots]}"
            print(f"  +2 flows {ups}, -2 flows {downs}, rounds left {rounds_left}: {sign}")

    cases = {case for rounds in range(1, 7) for case in histories(rounds)}
    assert all(sp.cancel(formula_gain(*case) - direct_gain(*case)) == 0 for case in cases)
    print(f"the closed formulas agree with the direct computation at all {len(cases)} cases")

    print("gain at (+2), two rounds left:   ", sp.factor(gain_up(2, odds(1))))
    print("gain at (+2), three rounds left: ", sp.factor(gain_up(3, odds(1))))
    print("gain at (+2), four rounds left:  ", sp.factor(gain_up(4, odds(1))))
    print("neutral history, three rounds left:", sp.factor(gain_neutral(3)))
    print("neutral history, four rounds left: ", sp.factor(gain_neutral(4)))
    print("history (-2), three rounds left:   ", sp.factor(gain_down(3, odds(1))))
    print("mu_4 =", [sp.N(root, 15) for root in roots_in_unit_interval(gain_up(3, odds(1)))])
    print("mu_5 =", [sp.N(root, 15) for root in roots_in_unit_interval(gain_up(4, odds(1)))])

    benchmark = {mu: sp.Rational(9, 10)}
    print("at mu = 9/10:")
    print("  gain at (+2), three rounds left:", gain_up(3, odds(1)).subs(benchmark))
    print("  gain at (+2), two rounds left:  ", gain_up(2, odds(1)).subs(benchmark))
    print("  neutral history, three rounds left:", gain_neutral(3).subs(benchmark))

    print("  n     r*_n     2^-n r*_n   mu = 1/(1 + r*_n)")
    for rounds in range(3, 9):
        zero = float(zero_of_gain_up(rounds))
        print(f"{rounds:3d}  {zero:9.6f}  {zero / 2**rounds:9.6f}  {1 / (1 + zero):9.6f}")
