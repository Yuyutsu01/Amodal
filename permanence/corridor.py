"""Task B: the agent pushes (or stops short of) an object, retreats, then must return to it.

Timeline: 6 open frames, k hidden steps of scripted motion, then 12 free steps, still hidden.
The lid covers the whole corridor, agent included, so every closed frame is one fixed image.
On half the episodes the push moves the object; on the rest it stops short. A model that
remembers but does not update fails the first half; one that tracks only itself fails the second.
"""
import numpy as np

from .render import AGENT_RGB, LID, OBJECT_RGB, blank, draw_box, draw_disc

PEEK, ACT_STEPS, SPEED = 6, 12, 0.06
AGENT_R, OBJECT_R = 0.05, 0.045
CONTACT = AGENT_R + OBJECT_R
TOL = 0.03
X_MIN, X_MAX = AGENT_R, 1 - OBJECT_R - CONTACT  # the object may touch the far wall
AGENT_START, GAP = (0.11, 0.30), (0.06, 0.30)  # always leaves room to retreat
MARGIN, MAX_LEG = 2 * TOL, 0.35  # least and greatest object travel, shortfall and retreat
LID_BOX = (0.0, 1.0, 0.40, 0.60)
MIN_K = 8  # fewer steps cannot cross the widest gap, move the object and retreat


def push(xa, xo, action):
    """One step of the corridor dynamics, any shape."""
    xa = np.clip(xa + SPEED * np.clip(action, -1, 1), X_MIN, X_MAX)
    return xa, np.maximum(xo, xa + CONTACT)


def _split(rng, total, steps):
    """Split a distance into uneven per-step moves, none faster than the speed limit."""
    even = total / steps
    uneven = total * rng.dirichlet(np.full(steps, 8.0)) - even
    return even + uneven * min(1.0, (SPEED - even) / max(uneven.max(), 1e-12))


def _script(rng, k, xa, gap, moved):
    """Forward then backward moves. The two distances are drawn independently."""
    for _ in range(10_000):
        n1 = rng.integers(1, k)
        n2 = k - n1
        if moved:
            room = min(MAX_LEG, 1 - OBJECT_R - (xa + CONTACT + gap), SPEED * n1 - gap)
            if room < MARGIN:
                continue
            forward = gap + rng.uniform(MARGIN, room)
        else:
            forward = gap - rng.uniform(MARGIN, gap)
            if forward > SPEED * n1:
                continue
        room = min(MAX_LEG, SPEED * n2, xa + forward - X_MIN)
        if room < MARGIN:
            continue
        back = rng.uniform(MARGIN, room)
        return np.concatenate([_split(rng, forward, n1), -_split(rng, back, n2)]) / SPEED
    raise RuntimeError(f"no valid script for k={k}, xa={xa:.3f}, gap={gap:.3f}, moved={moved}")


class CorridorTask:
    def __init__(self, n, k, seed):
        if k < MIN_K:
            raise ValueError(f"k must be at least {MIN_K}")
        rng = np.random.default_rng(seed)
        self.n, self.k, self.t = n, k, 0
        self.xa = rng.uniform(*AGENT_START, n)
        gap = rng.uniform(*GAP, n)
        self.xo = self.xa + CONTACT + gap
        self.moved = rng.random(n) < 0.5
        self.script = np.stack([_script(rng, k, *e) for e in zip(self.xa, gap, self.moved)])
        self.xa_start, self.xo_start = self.xa.copy(), self.xo.copy()
        self.furthest = self.xa.copy()  # furthest right the agent got during the script
        self.xo_before_return = None
        self.applied_actions = []

    @property
    def can_act(self):
        return self.t >= PEEK - 1 + self.k and not self.done

    @property
    def done(self):
        return self.t >= PEEK - 1 + self.k + ACT_STEPS

    @property
    def success(self):
        gap = self.xo - CONTACT - self.xa
        shift = self.xo - self.xo_before_return
        return (gap <= TOL + 1e-9) & (shift <= TOL + 1e-9)

    def render(self, closed):
        img = blank(self.n)
        if closed:
            draw_box(img, *LID_BOX, LID)
        else:
            draw_disc(img, self.xo, 0.5, OBJECT_R, OBJECT_RGB)
            draw_disc(img, self.xa, 0.5, AGENT_R, AGENT_RGB)
        return img

    def observe(self):
        return self.render(closed=self.t >= PEEK)

    def reveal(self):
        """What the camera would see if the lid opened now. For training and readouts only."""
        return self.render(closed=False)

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is over")
        i = self.t - (PEEK - 1)
        if self.can_act:
            a = np.clip(np.asarray(action, float)[:, 0], -1, 1)
        else:
            a = self.script[:, i] if i >= 0 else np.zeros(self.n)
        self.xa, self.xo = push(self.xa, self.xo, a)
        self.applied_actions.append(np.stack([a, np.zeros(self.n)], 1))
        self.t += 1
        if i < self.k:
            self.furthest = np.maximum(self.furthest, self.xa)
            self.xo_before_return = self.xo.copy()
        return self.observe()
