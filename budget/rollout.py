"""Puppeteer-Budget uses the exact same tree scheduler as Tree-GRPO."""

from aligned import rollout

METHOD = "puppeteer_budget"


class BudgetRouter(rollout.Router):
    """Rank parents before sampling. Reuse the one encoder call per decision."""

    prepared = None

    def get_state_representation(self, info):
        if self.prepared is None:
            return super().get_state_representation(info)
        self.x = self.prepared
        return self.x[None], 0.0

    def select(self, info, x, limit):
        self.prepared = x
        try:
            # The upstream forward pass still constructs the differentiable
            # categorical log-probs, entropy and kept trajectories itself.
            return self.route(info, limit)
        finally:
            self.prepared = None


def run_question(router, row, cfg):
    return rollout.run_question(router, row, METHOD, cfg)
