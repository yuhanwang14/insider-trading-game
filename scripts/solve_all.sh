#!/bin/sh
# Recompute every equilibrium stored in results/. The eleven-round game takes most of the time.
set -e

solve() {
    uv run -m scripts.solve "$@" --save
}

solve 0.9 3 4 5 6 7 8 9 10 11
solve 0.3 6 7 8 9
solve 0.5 4 5 6 7 8 9
solve 0.7 4 5 6 7 8 9
solve 0.95 4 5 6 7 8
solve 0.99 4 5 6

solve 0.9 2 3 4 5 6 7 --abstain --rho 1/3
solve 0.5 2 3 4 5 6 --abstain --rho 1/3
solve 0.7 2 3 4 5 6 --abstain --rho 1/3
for rho in 0.02 0.05 0.1 0.2 0.5 0.6 0.7 0.8 0.9; do
    solve 0.9 4 5 --abstain --rho "$rho"
done
