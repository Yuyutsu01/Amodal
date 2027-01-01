"""The model must not see hidden frames when imagining, and reveals must not alter the belief."""
import pytest
import torch

from permanence.models import WorldModel, regulariser

T = 12


@pytest.fixture
def setup():
    torch.manual_seed(0)
    m = WorldModel().eval()
    frames = torch.randint(0, 255, (4, T, 3, 64, 64), dtype=torch.uint8)
    return m, m.encode(frames), torch.rand(4, T - 1, 2) * 2 - 1


def test_imagining_ignores_frames_after_the_peek(setup):
    m, z, a = setup
    other = torch.cat([z[:, :6], torch.randn_like(z[:, 6:])], 1)
    imagine = torch.ones(4, dtype=torch.bool)
    assert torch.equal(m.roll(z, a, imagine), m.roll(other, a, imagine))
    assert not torch.equal(m.roll(z, a, ~imagine), m.roll(other, a, ~imagine))


def test_state_never_sees_the_frame_it_predicts(setup):
    m, z, a = setup
    other = z.clone()
    other[:, 8] += 1
    observe = torch.zeros(4, dtype=torch.bool)
    h1, h2 = m.roll(z, a, observe), m.roll(other, a, observe)
    assert torch.equal(h1[:, :8], h2[:, :8]) and not torch.equal(h1[:, 8], h2[:, 8])


def test_state_depends_on_actions(setup):
    m, z, a = setup
    imagine = torch.ones(4, dtype=torch.bool)
    assert not torch.equal(m.roll(z, a, imagine), m.roll(z, -a, imagine))


def test_lid_token_changes_the_prediction_only(setup):
    m, z, a = setup
    h = m.roll(z, a, torch.ones(4, dtype=torch.bool))
    is_open = torch.ones(4, T - 1, dtype=torch.bool)
    assert not torch.equal(m.predict(h, is_open), m.predict(h, ~is_open))


def test_parameter_count_is_in_the_planned_range():
    assert 3e6 <= sum(p.numel() for p in WorldModel().parameters()) <= 5e6


def test_regulariser_penalises_collapse():
    healthy, collapsed = torch.randn(4096, 32), torch.randn(4096, 1).expand(-1, 32)
    assert regulariser(healthy) < 0.2 < 1 < regulariser(collapsed)
    assert regulariser(torch.zeros(4096, 32)) > 0.5


def test_encoding_in_chunks_without_gradients_gives_the_same_result():
    m = WorldModel().eval()
    x = torch.randint(0, 255, (2, 700, 3, 64, 64), dtype=torch.uint8)
    with torch.no_grad():
        z = m.encode(x)
        assert z.shape == (2, 700, 128)
        assert torch.allclose(z[1, -5:], m.encode(x[1, -5:]), atol=1e-4)
