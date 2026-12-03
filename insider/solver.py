"""Equilibria by continuation in a fine on orders that are not honest.

Under a large enough fine honest trading is an equilibrium. The fine is lowered to zero
in steps. At each step the solver keeps a guess of the orders in use at every history,
makes those orders equally good by Newton's method, and corrects the guess until no
other order pays more and no order in use has a negative probability.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from insider.game import Game

TOLERANCE = 1e-9


def newton(residual, x, tol=1e-13, dense_limit=6000, max_iterations=60):
    """Root of residual near x, with complex-step derivatives and a backtracking line search."""
    size, step = len(x), 1e-20
    f = residual(x)
    for _ in range(max_iterations):
        if np.abs(f).max() < tol:
            break

        def derivative(direction, x=x):
            return residual(x + 1j * step * direction).imag / step

        if size <= dense_limit:
            jacobian, unit = np.empty((size, size)), np.zeros(size)
            for k in range(size):
                unit[k] = 1.0
                jacobian[:, k] = derivative(unit)
                unit[k] = 0.0
            try:
                move = np.linalg.solve(jacobian, -f)
            except np.linalg.LinAlgError:
                move = np.linalg.lstsq(jacobian, -f, rcond=None)[0]
        else:
            jacobian = LinearOperator((size, size), matvec=derivative, dtype=float)
            move, _ = gmres(jacobian, -f, rtol=1e-10, atol=0.0, restart=300, maxiter=8)
        scale, norm = 1.0, float(f @ f)
        while True:
            x_new = x + scale * move
            f_new = residual(x_new)
            if np.all(np.isfinite(f_new)) and float(f_new @ f_new) < (1 - 1e-4 * scale) * norm:
                break
            scale /= 2
            if scale < 1e-8:
                return x
        x, f = x_new, f_new
    return x


def indifferent(game, guess, support):
    """Strategy on a support that makes the orders in use at each history equally good."""
    used = support.sum(1)
    mixed, pure = np.flatnonzero(used >= 2), np.flatnonzero(used == 1)
    base = np.zeros(guess.shape)
    base[pure, support[pure].argmax(1)] = 1.0
    if not len(mixed):
        return base
    # The unknowns are the probabilities of the orders in use, except the last one at
    # each history, which takes the remaining probability.
    rows, columns = np.nonzero(support[mixed])
    last = guess.shape[1] - 1 - support[mixed][:, ::-1].argmax(1)
    free = columns != last[rows]
    at, order, reference = mixed[rows[free]], columns[free], last[rows[free]]

    def build(probabilities):
        strategy = base.astype(probabilities.dtype)
        strategy[at, order] = probabilities
        strategy[mixed, last] = 1 - strategy[mixed].sum(1)
        return strategy

    def differences(probabilities):
        values = game.order_values(build(probabilities))
        return values[at, order] - values[at, reference]

    return build(newton(differences, guess[at, order].astype(float)))


def settle(game, guess, support, max_corrections=80):
    """Equilibrium of the game near a guess, starting from a guess of its support.

    Returns the strategy, its support and the largest one-step gain, or None on failure.
    """
    support = support.copy()
    for _ in range(max_corrections):
        strategy = indifferent(game, guess, support)
        if not np.all(np.isfinite(strategy)):
            return None
        clipped = np.clip(strategy, 0, 1)
        clipped /= clipped.sum(1, keepdims=True)
        values = game.order_values(clipped)
        current = (clipped * values).sum(1, keepdims=True)
        drop = support & (strategy < 1e-12)
        add = ~support & (values > current + 1e-10)
        if not drop.any() and not add.any():
            return clipped, support, float((values.max(1) - current[:, 0]).max())
        support = (support & ~drop) | add
        empty = ~support.any(1)
        support[empty, values[empty].argmax(1)] = True
        guess = clipped.copy()
        guess[add] = 1e-4
    return None


def honest_fine(game_at):
    """Smallest fine at which honest trading is an equilibrium."""

    def gain(fine):
        game = game_at(fine)
        values = game.order_values(game.honest())
        return float((values.max(1) - values[:, 0]).max())

    if gain(0.0) <= 0:
        return 0.0
    low, high = 0.0, 1.0
    while gain(high) > 0:
        high *= 2
    for _ in range(60):
        middle = (low + high) / 2
        if gain(middle) > 0:
            low = middle
        else:
            high = middle
    return high


def solve(mu, rounds, *, abstain=False, rho=0.0, verbose=False):
    """Equilibrium strategy of the high-value type."""

    def game_at(fine):
        return Game(mu, rounds, abstain=abstain, rho=rho, fine=fine)

    def accepted(found):
        return found is not None and found[2] < TOLERANCE

    start = honest_fine(game_at)
    fine = start * (1 + 1e-9)
    strategy = game_at(fine).honest()
    found = settle(game_at(fine), strategy, strategy > 0.5)
    if not accepted(found):
        raise RuntimeError("honest trading is not an equilibrium at the starting fine")
    strategy, support, _ = found
    largest_step = max(start, 1e-3) / 10
    step = max(start, 1e-3) / 25
    previous = None
    while fine > 1e-15:
        target = max(fine - step, 0.0)
        guess = strategy
        if previous is not None and np.array_equal(previous[2], support):
            # Extrapolate from the last two equilibria while the support is unchanged.
            slope = (strategy - previous[1]) * (target - fine) / (fine - previous[0])
            guess = np.clip(strategy + slope, 1e-9, 1.0)
        found = settle(game_at(target), guess, support)
        if not accepted(found) and guess is not strategy:
            found = settle(game_at(target), strategy, support)
        if accepted(found):
            previous = (fine, strategy, support)
            fine = target
            strategy, support, _ = found
            if verbose:
                unknowns = int((support.sum(1) - 1).sum())
                print(f"    fine {fine:.6f}: {unknowns} mixing probabilities", flush=True)
            step = min(step * 1.5, largest_step)
        else:
            step /= 2
            if step < 1e-11:
                raise RuntimeError(f"the equilibrium could not be followed below fine {fine:.6g}")
    return strategy
