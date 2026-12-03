"""The multi-round call auction between an insider and a market maker."""

import numpy as np


class Game:
    """The game on the tree of public histories.

    A strategy has one row per history and one column per order of the high-value
    type, with the honest order (buy) first. The low-value type plays the mirror image.
    Histories are ordered by length and then with the first flow as the leading digit.
    """

    def __init__(self, mu, rounds, *, abstain=False, rho=0.0, fine=0.0):
        self.mu, self.rounds, self.abstain, self.rho = mu, rounds, abstain, rho
        orders = (1, 0, -1) if abstain else (1, -1)
        self.order_names = ("buy", "abstain", "sell") if abstain else ("buy", "sell")
        self.orders = np.array(orders, dtype=float)
        self.flows = sorted({order + noise for order in orders for noise in (1, -1)}, reverse=True)
        self.flow_given_order = np.zeros((len(orders), len(self.flows)))
        for row, order in enumerate(orders):
            for noise in (1, -1):
                self.flow_given_order[row, self.flows.index(order + noise)] = 0.5
        # The replacement trader abstains with probability rho. If the insider cannot
        # abstain, the odd flows this causes reveal its absence and are left out of the tree.
        replacement = {1: (1 - rho) / 2, 0: rho, -1: (1 - rho) / 2}
        self.flow_if_absent = sum(
            replacement[order] * self.flow_given_order[row] for row, order in enumerate(orders)
        )
        # The fine is charged on every order other than the honest one.
        self.costs = fine * (self.orders != 1)
        self.sizes = [len(self.flows) ** length for length in range(rounds)]
        self.histories = sum(self.sizes)

    @property
    def name(self):
        """Label of the game, also used as its file name in results/."""
        model = "abstain" if self.abstain else "base"
        replacement = f"_rho{self.rho:.3g}" if self.rho else ""
        return f"{model}_mu{self.mu:g}{replacement}_T{self.rounds:02d}"

    def honest(self):
        """The strategy that buys at every history."""
        strategy = np.zeros((self.histories, len(self.orders)))
        strategy[:, 0] = 1.0
        return strategy

    def by_round(self, strategy):
        """Split the rows of a strategy by history length."""
        return np.split(strategy, np.cumsum(self.sizes)[:-1])

    def position(self, history):
        """Index of a history, given as a tuple of flows, among those of its length."""
        index = 0
        for flow in history:
            index = index * len(self.flows) + self.flows.index(flow)
        return index

    def row(self, history):
        """Row of a history in a strategy."""
        return sum(self.sizes[: len(history)]) + self.position(history)

    def history(self, position, length):
        """The flows of the history at a position among those of a length."""
        flows = []
        for _ in range(length):
            position, digit = divmod(position, len(self.flows))
            flows.append(self.flows[digit])
        return tuple(reversed(flows))

    def prices(self, strategy):
        """Price after every history and the probability that the high type reaches it.

        Both are lists indexed by history length.
        """
        high = low = np.array([self.mu / 2])
        absent = np.array([1 - self.mu])
        prices, reach = [np.array([0.5])], [np.ones(1)]
        for sigma in self.by_round(strategy):
            high = (high[:, None] * (sigma @ self.flow_given_order)).ravel()
            low = (low[:, None] * (sigma[::-1, ::-1] @ self.flow_given_order)).ravel()
            absent = (absent[:, None] * self.flow_if_absent).ravel()
            prices.append((high + absent / 2) / (high + low + absent))
            reach.append(high / (self.mu / 2))
        return prices, reach

    def _backward(self, strategy, prices, best_reply=False):
        """Value of each order of the high type at every history, and its expected profit.

        Later play follows the strategy, or is optimal against the prices if best_reply is set.
        """
        flows = len(self.flows)
        stage = (self.flow_given_order * self.orders[:, None]).T
        later = np.zeros(flows**self.rounds)
        values = [None] * self.rounds
        for length, sigma in reversed(list(enumerate(self.by_round(strategy)))):
            margin = 1 - prices[length + 1].reshape(-1, flows)
            continuation = later.reshape(-1, flows) @ self.flow_given_order.T
            values[length] = margin @ stage + continuation - self.costs
            later = values[length].max(1) if best_reply else (sigma * values[length]).sum(1)
        return np.concatenate(values), later[0]

    def order_values(self, strategy):
        """Value of each order at every history when later play follows the strategy."""
        prices, _ = self.prices(strategy)
        return self._backward(strategy, prices)[0]

    def profit(self, strategy):
        """Expected profit of the high type."""
        prices, _ = self.prices(strategy)
        return float(self._backward(strategy, prices)[1])

    def deviation_gains(self, strategy):
        """Gain of a best reply to the prices of the strategy, and the largest gain from
        changing the order at a single history."""
        prices, _ = self.prices(strategy)
        values, profit = self._backward(strategy, prices)
        _, best = self._backward(strategy, prices, best_reply=True)
        one_step = (values.max(1) - (strategy * values).sum(1)).max()
        return float(best - profit), float(one_step)

    def expected_orders(self, strategy):
        """Expected number of each order of the high type in one game."""
        _, reach = self.prices(strategy)
        counts = sum(weight @ sigma for weight, sigma in zip(reach, self.by_round(strategy)))
        return dict(zip(self.order_names, counts.tolist()))


def show(history):
    """A history as text, for example (+2, 0, -2)."""
    return "(" + ", ".join(f"{flow:+d}" if flow else "0" for flow in history) + ")"
