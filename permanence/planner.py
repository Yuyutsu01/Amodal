"""Cross-entropy method planner, batched over episodes. Settings are frozen after Phase 1."""
import numpy as np

SAMPLES, ITERATIONS, ELITES = 256, 4, 32


def cem(cost, n, horizon, act_dim, rng, init=None):
    """Return the mean elite plan, shape (n, horizon, act_dim).

    cost maps actions (n, samples, horizon, act_dim) to costs (n, samples).
    init is an optional starting plan, usually the previous plan moved on by one step.
    """
    mean = np.zeros((n, horizon, act_dim)) if init is None else init
    std = np.ones_like(mean)
    for _ in range(ITERATIONS):
        noise = rng.standard_normal((n, SAMPLES, horizon, act_dim))
        actions = np.clip(mean[:, None] + std[:, None] * noise, -1, 1)
        best = np.argpartition(cost(actions), ELITES, axis=1)[:, :ELITES]
        elites = np.take_along_axis(actions, best[:, :, None, None], axis=1)
        mean, std = elites.mean(1), elites.std(1) + 1e-3
    return mean
