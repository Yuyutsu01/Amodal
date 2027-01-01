"""Each variant must differ from the action-conditioned model in one way only."""
import numpy as np
import pytest
import torch

from permanence.data import sample_batch
from permanence.models import EMBED, STATE, VARIANTS, WorldModel, given_actions, readout
from permanence.probes import decode
from train import losses, pixel_error, prediction_loss, to_device

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
LATENT = ("ac", "no-action", "shuffled-action", "no-reveal")


def setup(variant, reveal=9, n=16):
    torch.manual_seed(0)
    model = WorldModel(variant).to(DEVICE)
    heads = {"reveal": readout(EMBED).to(DEVICE), "state": torch.nn.Linear(STATE, 4).to(DEVICE)}
    return model, heads, to_device(sample_batch(np.random.default_rng(0), n, reveal), DEVICE)


def total(model, heads, data, seed=0):
    parts, _ = losses(model, heads, *data, np.random.default_rng(seed), np.random.default_rng(seed), 5)
    return sum(parts.values())


def test_all_six_planned_variants_exist():
    assert set(VARIANTS) == {"ac", "no-action", "shuffled-action", "no-reveal", "reconstruction", "tracker"}
    with pytest.raises(ValueError):
        WorldModel("no_action")


@pytest.mark.parametrize("variant", ["ac", "no-reveal", "reconstruction", "tracker"])
def test_true_actions_are_passed_through(variant):
    a = torch.randn(8, 5, 2)
    assert torch.equal(given_actions(variant, a, 2), a)


def test_no_action_model_gets_zeros():
    assert not given_actions("no-action", torch.randn(8, 5, 2), 2).any()


def test_shuffled_actions_come_whole_from_another_episode():
    a = torch.arange(8.0)[:, None, None].expand(8, 5, 2)
    for shift in (1, 2, 6):
        got = given_actions("shuffled-action", a, shift)
        assert (got == got[:, :1, :1]).all()  # one source episode each
        assert (got != a).all() and sorted(got[:, 0, 0].tolist()) == list(range(8))


@pytest.mark.parametrize("variant,uses", [("ac", True), ("no-reveal", True), ("reconstruction", True),
                                          ("no-action", False)])
def test_training_loss_depends_on_actions_only_where_planned(variant, uses):
    model, heads, data = setup(variant)
    changed = list(data)
    changed[2] = -data[2]
    with torch.no_grad():
        assert (total(model, heads, data) != total(model, heads, changed)).item() == uses


def test_shuffled_training_actions_stay_within_the_task():
    """Drawer actions have a y part and corridor actions do not, so mixing would name the task."""
    model, heads, data = setup("shuffled-action", n=32)
    got = []
    roll = model.roll
    model.roll = lambda z, action, *a, **k: got.append(action) or roll(z, action, *a, **k)
    for seed in range(20):
        total(model, heads, data, seed)
    for action in got:
        assert not action[::2, :, 1].any()  # corridor episodes are the even rows
        moved = data[2].abs().sum((1, 2)) > 0
        assert not (action == data[2]).all(-1).all(-1)[moved].any()


@pytest.mark.parametrize("variant", LATENT)
def test_only_the_no_reveal_model_gets_no_reward_for_the_reveal(variant):
    model, heads, data = setup(variant)
    held = {}

    def predict(h, is_open):
        p = WorldModel.predict(model, h, is_open)
        if h.dim() == 3:  # the full sequence, not one imagined step
            p.retain_grad()
            held["p"] = p
        return p

    model.predict = predict
    parts, _ = losses(model, heads, *data, np.random.default_rng(0), np.random.default_rng(0), 5)
    parts["predict"].backward()
    grad = held["p"].grad
    assert grad[:, :-1].any()
    assert grad[:, -1].any().item() == (variant != "no-reveal")


def test_dropping_the_reveal_leaves_the_other_terms_alone():
    z, pred = torch.randn(4, 10, 8, requires_grad=True), torch.randn(4, 9, 8)
    closed = torch.zeros(4, 10, dtype=torch.bool)
    closed[:, 6:9] = True
    with_it, without = prediction_loss(pred, z, closed, 5), prediction_loss(pred, z, closed, 0)
    reveal = (pred[:, -1] - z[:, -1]).pow(2).mean()
    assert torch.allclose(with_it - without, 5 * reveal)
    without.backward()
    assert z.grad[:, 1:-1].any() and not z.grad[:, -1].any()  # the encoder is not pulled either


def test_pixel_error_is_zero_only_for_the_right_image():
    _, _, data = setup("ac")
    frames = data[0]
    exact = frames.float() / 127.5 - 1
    assert pixel_error(exact, frames) == 0
    assert pixel_error(exact.roll(1, 0), frames) > 0


def test_only_the_reconstruction_model_has_a_decoder():
    for v in VARIANTS:
        keys = WorldModel(v).state_dict().keys()
        assert any(k.startswith("decoder") for k in keys) == (v == "reconstruction")
    m = WorldModel("reconstruction")
    assert m.decoder(torch.zeros(3, EMBED)).shape == (3, 3, 64, 64)


def test_reconstruction_has_no_anticollapse_term_and_learns_from_pixels():
    model, heads, data = setup("reconstruction")
    parts, _ = losses(model, heads, *data, np.random.default_rng(0), np.random.default_rng(0), 5)
    assert "reg" not in parts and {"autoencode", "pixels"} <= parts.keys()
    parts["autoencode"].backward()
    assert model.encoder[0].weight.grad.any() and not model.cell.weight_hh.grad


@pytest.mark.parametrize("reveal", [1, 2, 30])
@pytest.mark.parametrize("variant", sorted(["ac", "no-action", "shuffled-action", "no-reveal", "reconstruction", "tracker"]))
def test_every_variant_gives_a_finite_loss_at_every_reveal_time(variant, reveal):
    model, heads, data = setup(variant, reveal)
    loss = total(model, heads, data)
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


def test_variants_with_one_seed_train_on_the_same_episodes():
    after = []
    for v in VARIANTS:
        model, heads, data = setup(v)
        rng = np.random.default_rng(3)
        losses(model, heads, *data, rng, np.random.default_rng(4), 5)
        after.append(rng.random())
    assert len(set(after)) == 1


@pytest.mark.parametrize("variant", ["ac", "no-action", "shuffled-action"])
def test_evaluation_gives_each_model_the_actions_it_was_trained_with(variant):
    torch.manual_seed(0)
    model = WorldModel(variant).eval()
    heads = {"state": ("state", torch.nn.Linear(STATE, 4))}
    frames = np.random.default_rng(0).integers(0, 255, (6, 9, 64, 64, 3), dtype=np.uint8)
    actions = np.random.default_rng(1).uniform(-1, 1, (6, 8, 2))
    used = {"ac": actions, "no-action": 0 * actions, "shuffled-action": np.roll(actions, 1, 0)}[variant]
    got = decode(model, heads, frames, actions, True, "cpu", chunk=4)["state"]
    plain = WorldModel("ac").eval()
    plain.load_state_dict(model.state_dict())
    assert np.allclose(got, decode(plain, heads, frames, used, True, "cpu", chunk=4)["state"], atol=1e-5)
