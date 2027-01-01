"""Task A: an object is hidden in one of two cells; the first cell entered is the answer.

Timeline: 6 open frames, k closed frames with the agent held still, then 12 free steps.
All episodes in a batch run in lockstep.
"""
import numpy as np

from .render import AGENT_RGB, LID, OBJECT_RGB, WALL, blank, draw_box, draw_disc

PEEK, ACT_STEPS, SPEED = 6, 12, 0.06
AGENT_R, OBJECT_R = 0.05, 0.045
START = (0.21, 0.5)
OBJECT_X, CELL_Y = 0.78, np.array([0.25, 0.75])  # cell 0 is the bottom, cell 1 the top
DIVIDER = (0.55, 1.0, 0.45, 0.55)
LID_BOX = (0.60, 1.0, 0.05, 0.95)
ENTRY_X = 0.65  # the agent's whole body is past the lid edge; contact only happens later


def _blocked(p):
    x0, x1, y0, y1 = DIVIDER
    dx = np.maximum(np.maximum(x0 - p[..., 0], p[..., 0] - x1), 0)
    dy = np.maximum(np.maximum(y0 - p[..., 1], p[..., 1] - y1), 0)
    return dx**2 + dy**2 < AGENT_R**2 - 1e-12


def move_agent(p, action):
    """Agent dynamics, any leading shape. Slides along the divider one axis at a time."""
    step = SPEED * np.clip(action, -1, 1)
    q = p.copy()
    for axis in (0, 1):
        trial = q.copy()
        trial[..., axis] = np.clip(q[..., axis] + step[..., axis], AGENT_R, 1 - AGENT_R)
        q = np.where(_blocked(trial)[..., None], q, trial)
    return q


class DrawerTask:
    def __init__(self, n, k, seed, informative=True, cells=None):
        if k < 1:
            raise ValueError("k must be at least 1")
        self.n, self.k, self.informative, self.t = n, k, informative, 0
        rng = np.random.default_rng(seed)
        self.cell = rng.integers(0, 2, n) if cells is None else np.asarray(cells)
        self.agent = np.tile(START, (n, 1)).astype(float)
        self.choice = np.full(n, -1)
        self.applied_actions = []

    @property
    def can_act(self):
        return self.t >= PEEK + self.k - 1 and not self.done

    @property
    def done(self):
        return self.t >= PEEK + self.k - 1 + ACT_STEPS

    @property
    def success(self):
        return self.choice == self.cell

    @property
    def object_xy(self):
        return np.stack([np.full(self.n, OBJECT_X), CELL_Y[self.cell]], 1)

    def render(self, closed):
        img = blank(self.n)
        draw_disc(img, *self.object_xy.T, OBJECT_R, OBJECT_RGB)
        draw_box(img, *DIVIDER, WALL)
        if closed:
            draw_box(img, *LID_BOX, LID)
        draw_disc(img, *self.agent.T, AGENT_R, AGENT_RGB)
        return img

    def observe(self):
        return self.render(closed=self.t >= PEEK or not self.informative)

    def step(self, action):
        if self.done:
            raise RuntimeError("episode is over")
        free = self.can_act & (self.choice < 0)
        action = np.clip(action, -1, 1) * free[:, None]
        self.agent = move_agent(self.agent, action)
        self.applied_actions.append(action)
        entered = (self.choice < 0) & (self.agent[:, 0] >= ENTRY_X)
        self.choice[entered] = (self.agent[entered, 1] > 0.5).astype(int)
        self.t += 1
        return self.observe()
