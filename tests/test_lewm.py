"""LeWorldModel must fit our frozen evaluation, and its memory must end exactly where its window does."""
import numpy as np
import pytest
import torch

from lewm import CONTEXT, LeWM, reader
from lewm_eval import FastBelief, plan
from permanence.corridor import CorridorTask
from permanence.data import sample_batch
from permanence import model_planner
from permanence.model_planner import Belief
from permanence.probes import evaluate, play_script
from train import prediction_loss, to_device
from train_lewm import lewm_losses, window_loss

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def build(context):
    torch.manual_seed(0)
    model = LeWM(context).to(DEV)
    for block in model.jepa.predictor.transformer.layers:  # at initialisation these gates ignore everything
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.05)
        torch.nn.init.normal_(block.adaLN_modulation[-1].bias, std=0.5)
    return model.eval()


def batch(reveal=12, n=6):
    return to_device(sample_batch(np.random.default_rng(0), n, reveal), DEV)


def test_the_published_sizes_are_kept():
    for context in CONTEXT.values():
        jepa = LeWM(context).jepa
        assert jepa.predictor.pos_embedding.shape == (1, context, 192)
        assert len(jepa.predictor.transformer.layers) == 6 and len(jepa.encoder.encoder.layer) == 12
    assert CONTEXT["short"] == 3


def test_the_lid_flag_is_read_from_the_frame():
    frames, index, _, closed, _ = batch()
    assert torch.equal(build(3).encode(frames)[index][..., -1] == 1, ~closed)


@torch.no_grad()
@pytest.mark.parametrize("context,remembers", [(3, False), (35, True)])
def test_memory_ends_where_the_window_does(context, remembers):
    """Change only the six open frames, then ask twelve hidden steps later."""
    model = build(context)
    frames, index, action, _, _ = batch()
    z = model.encode(frames)[index][:, :-1]
    other = z.clone()
    other[:, :6, :-1] += torch.randn_like(other[:, :6, :-1])
    watch = torch.zeros(len(z), dtype=torch.bool, device=DEV)
    opened = ~watch
    a, b = (model.predict(model.roll(x, action, watch)[:, -1], opened) for x in (z, other))
    assert ((a - b).abs().max() > 1e-3) == remembers


@torch.no_grad()
@pytest.mark.parametrize("context", [3, 35])
def test_training_and_stepwise_use_give_the_same_prediction(context):
    model = build(context)
    frames, index, action, closed, _ = batch()
    z = model.encode(frames)[index]
    pred, target = model.windows(z, action)
    h = model.roll(z[:, :-1], action, torch.zeros(len(z), dtype=torch.bool, device=DEV))
    step = model.predict(h, ~closed[:, 1:])[..., :-1]
    assert int(target[-1, -1]) == z.shape[1] - 1
    torch.testing.assert_close(pred[:, -1, -1], step[:, -1], atol=1e-4, rtol=1e-3)
    if context == 35:
        torch.testing.assert_close(pred[:, 0], step, atol=1e-4, rtol=1e-3)


@torch.no_grad()
def test_the_question_about_the_lid_changes_the_answer():
    model = build(35)
    frames, index, action, _, _ = batch()
    z = model.encode(frames)[index][:, :-1]
    watch = torch.zeros(len(z), dtype=torch.bool, device=DEV)
    h = model.roll(z, action, watch)[:, -1]
    assert (model.predict(h, watch) - model.predict(h, ~watch))[..., :-1].abs().max() > 1e-3


def test_one_long_window_gives_our_own_loss():
    frames, index, action, closed, _ = batch()
    z = torch.randn(6, 18, 192)[:, :closed.shape[1]]
    pred = torch.randn(6, closed.shape[1] - 1, 192)
    target = torch.arange(1, closed.shape[1])[None]
    ours = prediction_loss(pred, z, closed.cpu(), 5.0)
    torch.testing.assert_close(window_loss(pred[:, None], target, z, closed.cpu(), 5.0), ours)


@pytest.mark.parametrize("context", [3, 35])
def test_every_part_learns(context):
    model, head = build(context).train(), reader().to(DEV)
    parts, _ = lewm_losses(model, head, *batch(), 5.0)
    sum(parts.values()).backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters() if p.requires_grad)
    z = model.encode(batch()[0]).detach()
    assert head(z).shape == (len(z), 4)


@pytest.mark.parametrize("context", [3, 35])
def test_the_frozen_scoring_accepts_it(context):
    model, head = build(context), reader().to(DEV)
    rows = evaluate(model, {"reveal": ("reveal", head)}, DEV, n=4, drawer_ks=(1,), corridor_ks=(30,))
    assert {(r["task"], r["regime"]) for r in rows} == {(t, g) for t in "AB" for g in ("observed", "imagined")}


@pytest.mark.parametrize("context,horizon", [(3, 2), (35, 1), (35, 5)])
def test_fast_planning_imagines_exactly_what_the_frozen_planner_does(context, horizon):
    model, head = build(context), reader().to(DEV)
    plans = np.random.default_rng(0).uniform(-1, 1, (3, 4, horizon, 2))
    slow, fast = (kind(model, head, CorridorTask(3, 8, 0), DEV).imagine(plans) for kind in (Belief, FastBelief))
    assert slow.std() > 1e-3
    torch.testing.assert_close(fast, slow, atol=1e-4, rtol=1e-3)


def test_fast_planning_keeps_up_as_the_episode_goes_on():
    model, head = build(35), reader().to(DEV)
    slow, fast = (kind(model, head, CorridorTask(3, 8, 0), DEV) for kind in (Belief, FastBelief))
    task = CorridorTask(3, 8, 0)
    play_script(task)
    for _ in range(2):
        task.step(np.full((3, 2), 0.3))
        slow.update(task), fast.update(task)
    plans = np.random.default_rng(0).uniform(-1, 1, (3, 4, 3, 2))
    torch.testing.assert_close(fast.imagine(plans), slow.imagine(plans), atol=1e-4, rtol=1e-3)


def test_planning_runs_through_the_frozen_planner(monkeypatch):
    monkeypatch.setattr("permanence.planner.ITERATIONS", 1)
    monkeypatch.setattr("permanence.planner.SAMPLES", 33)
    r = plan(build(35), reader().to(DEV), CorridorTask(2, 8, 0), np.random.default_rng(0), DEV)
    assert r["success"].shape == r["gap_error"].shape == (2,)
    assert model_planner.Belief is Belief


def test_the_regulariser_weight_scales_only_the_regulariser():
    model, head = build(35), reader().to(DEV)
    data, out = batch(), []
    for weight in (0.09, 0.9):
        torch.manual_seed(1)
        out.append(lewm_losses(model, head, *data, 5.0, weight)[0])
    torch.testing.assert_close(out[1]["sigreg"], 10 * out[0]["sigreg"])
    torch.testing.assert_close(out[1]["predict"], out[0]["predict"])


def test_the_longest_script_fits_the_long_window():
    frames, actions = play_script(CorridorTask(2, 30, 0))
    assert actions.shape[1] == CONTEXT["long"]
