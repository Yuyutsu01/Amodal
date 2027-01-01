"""Training batches: right pixels, right physics, one reveal, no clue about the hidden state."""
import numpy as np
import pytest
import torch

from permanence.corridor import CONTACT, CorridorTask, push
from permanence.data import MAX_REVEAL, distinct_frames, sample_batch, sample_reveal
from permanence.drawer import DrawerTask, move_agent
from permanence.torch_render import render

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def as_numpy(img):
    return img.permute(0, 2, 3, 1).cpu().numpy()


@pytest.mark.parametrize("closed", [False, True])
def test_gpu_renderer_matches_the_environment_bit_for_bit(closed):
    rng = np.random.default_rng(0)
    a = DrawerTask(200, k=1, seed=0)
    a.agent = rng.uniform(0.05, 0.95, (200, 2))
    b = CorridorTask(200, k=8, seed=0)
    for task, corridor, agent, obj in (
        (a, False, a.agent, a.object_xy),
        (b, True, np.stack([b.xa, np.full(200, 0.5)], 1), np.stack([b.xo, np.full(200, 0.5)], 1)),
    ):
        got = render(*(torch.tensor(v, device=DEVICE) for v in
                       (agent, obj, np.full(200, corridor), np.full(200, closed))))
        assert np.array_equal(as_numpy(got), task.render(closed))


def test_batch_shapes_and_lid_schedule():
    b = sample_batch(np.random.default_rng(0), 64, reveal=9)
    assert b.agent.shape == b.obj.shape == (64, 15, 2) and b.action.shape == (64, 14, 2)
    informed = ~b.uninformative
    assert b.closed[informed].tolist() == [[False] * 6 + [True] * 8 + [False]] * informed.sum()
    assert b.closed[~informed].tolist() == [[True] * 14 + [False]] * (~informed).sum()


def test_batch_follows_the_environment_physics():
    b = sample_batch(np.random.default_rng(1), 400, reveal=MAX_REVEAL)
    c = b.corridor
    for t in range(b.action.shape[1]):
        assert np.allclose(move_agent(b.agent[~c, t], b.action[~c, t]), b.agent[~c, t + 1])
        xa, xo = push(b.agent[c, t, 0], b.obj[c, t, 0], b.action[c, t, 0])
        assert np.allclose(xa, b.agent[c, t + 1, 0]) and np.allclose(xo, b.obj[c, t + 1, 0])
    assert (b.obj[~c] == b.obj[~c][:, :1]).all()


def test_nothing_moves_while_the_lid_is_open():
    b = sample_batch(np.random.default_rng(2), 200, reveal=5)
    assert not b.action[:, :5].any()


def test_corridor_episodes_mix_moved_and_not_moved():
    b = sample_batch(np.random.default_rng(3), 4000, reveal=16)
    c = b.corridor
    moved = b.obj[c, -1, 0] > b.obj[c, 0, 0] + 0.02
    assert 0.3 < moved.mean() < 0.7
    assert (b.agent[c, -1, 0] < b.obj[c, -1, 0] - CONTACT - 0.05).mean() > 0.3


def test_drawer_wandering_never_depends_on_the_cell():
    b = sample_batch(np.random.default_rng(4), 20000, reveal=20)
    a = ~b.corridor
    top = b.obj[a, 0, 1] > 0.5
    assert abs(np.corrcoef(top, b.agent[a, -1, 1])[0, 1]) < 0.035
    assert (b.agent[a, -1, 0] > 0.65).mean() > 0.2  # the cells are visited


def test_same_seed_gives_the_same_batch():
    a, b = (sample_batch(np.random.default_rng(5), 32, reveal=7) for _ in range(2))
    assert np.array_equal(a.agent, b.agent) and np.array_equal(a.action, b.action)


def test_encoding_distinct_frames_once_changes_nothing():
    b = sample_batch(np.random.default_rng(6), 64, reveal=20)
    keep, back = distinct_frames(b)
    assert len(keep) < 0.4 * b.closed.size
    put = lambda v: torch.tensor(v.reshape(-1, *v.shape[2:]), device=DEVICE)
    corridor = np.repeat(b.corridor[:, None], b.closed.shape[1], 1)
    full = render(*map(put, (b.agent, b.obj, corridor, b.closed)))
    keep, back = torch.tensor(keep, device=DEVICE), torch.tensor(back, device=DEVICE)
    assert torch.equal(full[keep][back], full)


def test_reveals_cover_every_duration_and_favour_short_ones():
    rng = np.random.default_rng(0)
    r = np.array([sample_reveal(rng) for _ in range(20000)])
    counts = np.bincount(r, minlength=MAX_REVEAL + 1)
    assert counts[0] == 0 and len(counts) == MAX_REVEAL + 1
    assert counts[1] > 0.08 * len(r) and counts[1:].min() > 0.01 * len(r)
