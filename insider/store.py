"""The equilibrium strategies stored in results/."""

from pathlib import Path

import numpy as np

from insider.game import Game

RESULTS = Path(__file__).resolve().parents[1] / "results"


def save(game, strategy):
    RESULTS.mkdir(exist_ok=True)
    np.savez_compressed(
        RESULTS / f"{game.name}.npz",
        strategy=strategy,
        mu=game.mu,
        rounds=game.rounds,
        abstain=game.abstain,
        rho=game.rho,
    )


def read(file):
    """The game and the strategy in a file."""
    with np.load(file) as data:
        game = Game(
            float(data["mu"]),
            int(data["rounds"]),
            abstain=bool(data["abstain"]),
            rho=float(data["rho"]),
        )
        return game, data["strategy"]


def load(mu, rounds, *, abstain=False, rho=0.0):
    """The stored game with these parameters and its strategy."""
    game = Game(mu, rounds, abstain=abstain, rho=rho)
    return read(RESULTS / f"{game.name}.npz")


def stored():
    """Every stored game with its strategy."""
    return [read(file) for file in sorted(RESULTS.glob("*.npz"))]
