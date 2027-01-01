"""Planning with a model must behave like planning with the belief that model holds."""
import numpy as np
import pytest
import torch

from permanence.corridor import CONTACT, CorridorTask, push
from permanence.data import sample_batch
from permanence.drawer import DrawerTask, move_agent
from permanence.metrics import failure_slope
from permanence.model_planner import Belief, plan_with_model
from permanence.models import EMBED, WorldModel, readout
from permanence.probes import decode, play_script
from planning_eval import h3_summary


class KnownModel:
    """Reads positions from the pixels and applies the true dynamics, so its belief is known.

    A state or embedding is (agent x, y, object x, y, agent seen, object seen).
    updates=False freezes the hidden object: a snapshot memory.
    """
    is_tracker, variant = False, "ac"

    def __init__(self, corridor, updates=True):
        self.corridor, self.updates = corridor, updates

    def encode(self, frames):
        f = frames.cpu().numpy().astype(int)
        c = (np.arange(64) + 0.5) / 64
        out = np.zeros((*f.shape[:-3], 6), np.float32)
        for i, rgb in ((0, (40, 60, 200)), (2, (200, 40, 40))):
            hit = np.all([f[..., j, :, :] == v for j, v in enumerate(rgb)], 0)
            count = hit.sum((-1, -2))
            out[..., i] = (hit * c).sum((-1, -2)) / np.maximum(count, 1)
            out[..., i + 1] = (hit * c[::-1, None]).sum((-1, -2)) / np.maximum(count, 1)
            out[..., 4 + i // 2] = count > 0
        return torch.as_tensor(out, device=frames.device)

    def step(self, h, z, action):
        s, z, a = (v.double().cpu().numpy() for v in (h, z, action))
        s = s.copy()
        for i in (0, 2):
            seen = z[..., 4 + i // 2] > 0
            s[seen, i:i + 2] = z[seen, i:i + 2]
        if self.corridor:
            xa, xo = push(s[..., 0], s[..., 2], a[..., 0])
            s[..., 0] = xa
            s[..., 2] = xo if self.updates else s[..., 2]
        else:
            s[..., :2] = move_agent(s[..., :2], a)
        return torch.as_tensor(s, device=h.device, dtype=torch.float32)

    def predict(self, h, is_open):
        return torch.cat([h[..., :4], is_open[..., None].expand(*h.shape[:-1], 2).to(h.dtype)], -1)

    def roll(self, z, action, imagine, blank=False):
        h, out = torch.zeros(len(z), 6, device=z.device), []
        for t in range(action.shape[1]):
            h = self.step(h, z[:, t], action[:, t])
            out.append(h)
        return torch.stack(out, 1)


first_four = lambda e: e[..., :4]


def test_a_perfect_model_solves_the_drawer():
    task = DrawerTask(40, k=4, seed=0)
    r = plan_with_model(KnownModel(False), first_four, task, np.random.default_rng(0), "cpu")
    assert r["success"].mean() >= 0.95 and r["error"].max() < 0.02


def test_a_perfect_model_solves_both_corridor_types():
    task = CorridorTask(60, k=12, seed=0)
    r = plan_with_model(KnownModel(True), first_four, task, np.random.default_rng(0), "cpu")
    assert min(r["success"][task.moved].mean(), r["success"][~task.moved].mean()) >= 0.9
    assert r["error"].max() < 0.02


def test_a_snapshot_model_fails_only_when_the_object_moved():
    task = CorridorTask(60, k=12, seed=0)
    r = plan_with_model(KnownModel(True, updates=False), first_four, task, np.random.default_rng(0), "cpu")
    assert r["success"][task.moved].mean() <= 0.05 and r["success"][~task.moved].mean() >= 0.9
    assert np.allclose(r["error"], task.xo_before_return - task.xo_start, atol=0.02)


@pytest.mark.parametrize("make", [DrawerTask, CorridorTask])
def test_belief_matches_the_probe_and_a_full_replay(make):
    """Stepping through an episode must give the state the model was trained to reach."""
    torch.manual_seed(0)
    model, head = WorldModel().eval(), readout(EMBED)
    task = make(5, k=8, seed=3)
    belief = Belief(model, head, task, "cpu")
    frames, actions = play_script(make(5, k=8, seed=3))
    probe = decode(model, {"r": ("reveal", head)}, frames, actions, False, "cpu")["r"]
    assert np.allclose(belief.read().numpy(), probe, atol=1e-5)

    rng, seen = np.random.default_rng(0), [task.observe()]
    for _ in range(12):
        seen.append(task.step(rng.uniform(-1, 1, (5, 2))))
        belief.update(task)
    every = np.concatenate([frames[:, :-1], np.stack(seen, 1)], 1)
    z = model.encode(torch.tensor(every).permute(0, 1, 4, 2, 3))
    a = torch.tensor(np.stack(task.applied_actions, 1), dtype=torch.float32)
    h = model.roll(z, a, torch.zeros(5, dtype=torch.bool))[:, -1]
    assert torch.allclose(belief.h, h, atol=1e-5)


def test_imagined_plans_follow_training_on_the_models_own_predictions():
    """One real frame, then the model's closed-lid predictions, as in the imagined regime."""
    torch.manual_seed(0)
    model, head = WorldModel().eval(), readout(EMBED)
    task = CorridorTask(3, k=8, seed=0)
    belief = Belief(model, head, task, "cpu")
    plans = np.random.default_rng(0).uniform(-1, 1, (3, 4, 5, 2))
    got = belief.imagine(plans)
    h, x = belief.h[1], belief.z[1]
    shut = torch.zeros((), dtype=torch.bool)
    with torch.no_grad():
        for a in torch.tensor(plans[1, 2], dtype=torch.float32):
            h = model.step(h[None], x[None], a[None])[0]
            x = model.predict(h, shut)
        want = head(model.predict(h, ~shut))
    assert torch.allclose(got[1, 2], want, atol=1e-5)


def test_models_without_true_actions_cannot_plan():
    for variant in ("no-action", "shuffled-action"):
        with pytest.raises(ValueError):
            plan_with_model(WorldModel(variant), None, CorridorTask(2, 8, 0), np.random.default_rng(0), "cpu")


def test_failure_slope_recovers_a_known_effect_within_k():
    rng = np.random.default_rng(0)
    k = np.repeat([8, 12, 16], 20_000)
    error = rng.exponential(0.02, len(k))
    base = {8: -3.0, 12: -2.0, 16: -1.0}
    logit = np.array([base[i] for i in k]) + 50 * error
    failed = rng.random(len(k)) < 1 / (1 + np.exp(-logit))
    assert failure_slope(failed, error, k) == pytest.approx(0.5, abs=0.03)  # per 0.01 of error
    # k alone drives both here, so the slope within k must be zero
    error = 0.001 * k + rng.exponential(0.01, len(k))
    failed = rng.random(len(k)) < np.array([{8: 0.1, 12: 0.3, 16: 0.6}[i] for i in k])
    assert failure_slope(failed, error, k) == pytest.approx(0, abs=0.05)


def test_failure_slope_is_undefined_without_both_outcomes():
    assert np.isnan(failure_slope(np.zeros(10, bool), np.ones(10), np.full(10, 8)))


def test_gap_error_counts_a_wrong_belief_about_the_agents_own_position():
    """H3 uses the gap error. The object error misses a model that misplaces only itself."""
    def shifted(e):
        out = e[..., :4].clone()
        out[..., 0] += 0.05
        return out

    r = plan_with_model(KnownModel(True), shifted, CorridorTask(20, 8, 0), np.random.default_rng(0), "cpu")
    assert r["error"].max() < 0.02 and np.allclose(r["gap_error"], 0.05, atol=0.02)


def test_gap_error_ignores_a_shift_of_the_whole_scene():
    r = plan_with_model(KnownModel(True), lambda e: e[..., :4] + 0.05, CorridorTask(20, 8, 0), np.random.default_rng(0), "cpu")
    assert r["error"].min() > 0.03 and r["gap_error"].max() < 0.02


def test_h3_uses_the_gap_error_and_leaves_out_k_30():
    rng = np.random.default_rng(0)
    gap = rng.exponential(0.02, 2000)
    fail = rng.random(2000) < 1 / (1 + np.exp(2 - 50 * gap))
    useful = [dict(k=k, success=(~fail).tolist(), gap_error=gap.tolist(), error=rng.random(2000).tolist()) for k in (8, 12, 16)]
    wrecked = dict(k=30, success=[False] * 2000, gap_error=[0.0] * 2000, error=[0.0] * 2000)
    h3 = h3_summary(useful + [wrecked])
    assert h3["slope"] == pytest.approx(0.5, abs=0.1) and abs(h3["object_slope"]) < 0.01
    assert h3["failure_rate"] == pytest.approx(fail.mean(), abs=1e-3) and h3["testable"]
