"""Training episodes for both tasks, with one lid reveal at the end.

Frames 0-5 are open and still. The lid then closes, and frame 5 + reveal is open again, so the
model is trained to say what is there after 1 to MAX_REVEAL hidden steps. Motion is random and
never depends on where the object is.
"""
from dataclasses import dataclass

import numpy as np

from .corridor import AGENT_START, CONTACT, GAP, X_MIN, push
from .drawer import CELL_Y, OBJECT_X, PEEK, SPEED, START, move_agent

MAX_REVEAL = 30
MAX_LEGS = 3  # training motion turns at most twice; more turns are held out
UNINFORMATIVE = 0.1  # share of drawer episodes whose peek shows a closed lid


@dataclass
class Batch:
    agent: np.ndarray  # (n, T, 2)
    obj: np.ndarray  # (n, T, 2)
    action: np.ndarray  # (n, T - 1, 2), as applied
    closed: np.ndarray  # (n, T) bool
    corridor: np.ndarray  # (n,) bool
    uninformative: np.ndarray  # (n,) bool


def _toward(rng, position, target, speed):
    noise = rng.normal(0, 0.15, position.shape)
    return np.clip(np.clip((target - position) / SPEED, -1, 1) * speed + noise, -1, 1)


def _legs(rng, n, steps):
    """Which leg of the motion each step belongs to, shape (n, steps)."""
    turns = rng.integers(0, max(steps, 2), (n, MAX_LEGS - 1))
    return (np.arange(steps)[None, :, None] >= turns[:, None]).sum(-1)


def sample_batch(rng, n, reveal):
    T = PEEK + reveal
    corridor = np.arange(n) % 2 == 0
    nc = corridor.sum()
    uninformative = ~corridor & (rng.random(n) < UNINFORMATIVE)
    closed = np.zeros((n, T), bool)
    closed[:, PEEK:-1] = True
    closed[uninformative, :-1] = True

    agent, obj = np.full((n, T, 2), 0.5), np.full((n, T, 2), 0.5)
    action = np.zeros((n, T - 1, 2))
    xa = rng.uniform(*AGENT_START, nc)
    xo = xa + CONTACT + rng.uniform(*GAP, nc)
    p = np.tile(START, (n - nc, 1)).astype(float)
    obj[~corridor] = np.stack([np.full(n - nc, OBJECT_X), CELL_Y[rng.integers(0, 2, n - nc)]], 1)[:, None]

    legs = _legs(rng, n, reveal)
    speed = rng.uniform(0.3, 1.0, (n, MAX_LEGS))
    speed[~corridor] = rng.uniform(0.6, 1.0, (n - nc, MAX_LEGS))
    to_x = rng.uniform(X_MIN, 0.55, (nc, MAX_LEGS))
    to_x[:, 0] = xa + rng.uniform(0, 0.45, nc)  # about half the episodes move the object
    to_p = rng.uniform(0.05, 0.95, (n - nc, MAX_LEGS, 2))
    either = 0.25 + 0.5 * rng.integers(0, 2, n - nc)  # head for a random cell first
    to_p[:, 0] = np.stack([rng.uniform(0.5, 0.95, n - nc), either + rng.uniform(-0.15, 0.15, n - nc)], 1)
    hold = rng.integers(0, 21, n - nc) * (rng.random(n - nc) < 0.4)  # drawer agents often wait

    for t in range(T):
        agent[corridor, t, 0], obj[corridor, t, 0], agent[~corridor, t] = xa, xo, p
        i = t - (PEEK - 1)
        if i < 0 or t == T - 1:
            continue
        leg, rows = legs[:, i], np.arange(n)
        v, c, d = speed[rows, leg], np.arange(nc), np.arange(n - nc)
        ax = _toward(rng, xa, to_x[c, leg[corridor]], v[corridor])
        ap = _toward(rng, p, to_p[d, leg[~corridor]], v[~corridor, None]) * (i >= hold)[:, None]
        action[corridor, t, 0], action[~corridor, t] = ax, ap
        xa, xo = push(xa, xo, ax)
        p = move_agent(p, ap)
    return Batch(agent, obj, action, closed, corridor, uninformative)


def distinct_frames(b):
    """Indices of one copy of each distinct image, and the index that rebuilds the full batch.

    Most frames repeat: the peek is still, waiting agents do not move, and every closed corridor
    frame is one image. Encoding each image once is exact because the encoder treats frames
    independently.
    """
    corridor = np.broadcast_to(b.corridor[:, None], b.closed.shape)
    agent = np.where((b.closed & corridor)[..., None], 0, b.agent)
    obj = np.where(b.closed[..., None], 0, b.obj)
    key = np.concatenate([agent, obj, b.closed[..., None], corridor[..., None]], -1).reshape(-1, 6)
    rows = np.ascontiguousarray(key).view(np.dtype((np.void, key.dtype.itemsize * 6))).ravel()
    _, keep, back = np.unique(rows, return_index=True, return_inverse=True)
    return keep, back.ravel()


def sample_reveal(rng):
    """Hidden steps before the reveal, 1 to MAX_REVEAL. Half uniform, half favouring short ones.

    With uniform sampling alone, reveals right after the peek were too rare to be learned.
    """
    if rng.random() < 0.5:
        return int(rng.integers(1, MAX_REVEAL + 1))
    return int(np.exp(rng.uniform(0, np.log(MAX_REVEAL + 1))))
