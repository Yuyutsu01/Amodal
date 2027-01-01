"""Checks that the hidden state cannot be read from anything but the peek and the actions."""
import numpy as np

from .corridor import TOL

FREE = 12


def _frames(task, seed=0):
    """Play a whole episode batch with random free actions. Yields (t, frame)."""
    rng = np.random.default_rng(seed)
    yield task.t, task.observe()
    while not task.done:
        yield_frame = task.step(rng.uniform(-1, 1, (task.n, 2)))
        yield task.t, yield_frame


def drawer_pixels_differing(make, k, n, **kw):
    """Pixels that differ between twin episodes with the object in opposite cells, lid closed."""
    twins = [make(n, k, 0, **kw) for _ in range(2)]
    twins[1].cell = 1 - twins[0].cell
    pairs = zip(*(_frames(t) for t in twins))
    return sum(int((a != b).any(-1).sum()) for (t, a), (_, b) in pairs if t >= 6)


def corridor_pixels_differing(make, k, n):
    """Pixels that differ from one fixed image over all hidden frames and episodes."""
    hidden = [f for t, f in _frames(make(n, k, 0)) if t >= 6]
    return sum(int((f != hidden[-1][:1]).any(-1).sum()) for f in hidden)


def cell_balance_z(make, n):
    return float((make(n, 1, 0).cell.mean() - 0.5) / (0.5 / np.sqrt(n)))


def replays_bitwise(make, k, n=50):
    a, b = ([f for _, f in _frames(make(n, k, 5))] for _ in range(2))
    return all(np.array_equal(x, y) for x, y in zip(a, b))


def uniform_ks(x, low, high):
    """Kolmogorov-Smirnov distance to uniform, times sqrt(n). Above 1.95 means p < 0.001."""
    u = (np.sort(x) - low) / (high - low)
    n, i = len(u), np.arange(len(u))
    return float(max((u - i / n).max(), ((i + 1) / n - u).max()) * np.sqrt(n))


def vision_free_targets(furthest, contact, bins=30):
    """Best stopping point for each furthest-reach bin, knowing the actions but not the peek.

    Distances are relative to the agent's start. Targets are offsets from the furthest reach.
    """
    edges = np.quantile(furthest, np.linspace(0, 1, bins + 1)[1:-1])
    which = np.digitize(furthest, edges)
    offsets = np.linspace(-0.05, 0.65, 281)
    best = np.zeros(bins)
    for b in range(bins):
        m = which == b
        if m.any():
            hit = np.abs(furthest[m, None] + offsets - contact[m, None]) <= TOL
            best[b] = offsets[hit.mean(0).argmax()]
    return edges, best


def vision_free_hits(furthest, contact):
    """Fit the best vision-free rule on even episodes and score it on odd ones."""
    edges, best = vision_free_targets(furthest[::2], contact[::2])
    f, c = furthest[1::2], contact[1::2]
    return np.abs(f + best[np.digitize(f, edges)] - c) <= TOL


def vision_free_ceiling(furthest, contact):
    return float(vision_free_hits(furthest, contact).mean())
