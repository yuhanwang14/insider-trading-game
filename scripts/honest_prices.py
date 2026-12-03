"""Honest trading as an equilibrium: the critical values mu_T and the first failing horizon.

Evaluates the gain from one sale at every history under honest prices.

Usage: uv run -m scripts.honest_prices
"""

from insider.honest import critical_mu, first_failing_horizon, honest_price, largest_deviation_gain

if __name__ == "__main__":
    prices = ", ".join(f"{honest_price(0.9, ups, 0):.4f}" for ups in range(4))
    print(f"mu = 0.9: honest prices after 0, 1, 2, 3 flows of +2: {prices}")

    print("T <= 3: largest gain from one sale over a grid of mu")
    grid = [i / 200 for i in range(1, 200)]
    for rounds in (1, 2, 3):
        print(f"  T = {rounds}: {max(largest_deviation_gain(mu, rounds)[0] for mu in grid):.6f}")

    print("T >= 4: honest trading is an equilibrium exactly for mu <= mu_T")
    print("  The last column is the history where the gain vanishes at mu_T,")
    print("  as (flows of +2, flows of -2, rounds left).")
    print("   T      mu_T    mu_T/(1-mu_T)  2^(T-5) mu_T/(1-mu_T)")
    for rounds in range(4, 21):
        mu = critical_mu(rounds)
        odds = mu / (1 - mu)
        history = largest_deviation_gain(mu, rounds)[1]
        scaled = odds * 2 ** (rounds - 5)
        print(f"  {rounds:2d}  {mu:.8f}  {odds:.8f}     {scaled:.8f}          {history}")

    print("first failing horizon T*(mu)")
    for mu in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
        print(f"  mu = {mu:.2f}: T* = {first_failing_horizon(mu)}")
