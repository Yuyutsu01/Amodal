"""The extra checks must separate what they claim to separate."""
import numpy as np
import torch

from belief_checks import fit_probe, gap_table, slopes


def episodes(rng, effect, n=4000):
    """Moved episodes have larger errors and fail more. effect: log-odds per 0.01 of error."""
    out = []
    for k in (8, 12, 16):
        moved = rng.random(n) < 0.5
        gap = np.abs(rng.normal(0, 0.01, n)) + 0.02 * moved
        p = 1 / (1 + np.exp(-(-2 + 2 * moved + effect * gap / 0.01)))
        out.append(dict(k=k, moved=moved.tolist(), gap_error=gap.tolist(), success=(rng.random(n) > p).tolist()))
    return out


def test_a_link_due_only_to_episode_type_disappears_once_type_is_allowed_for():
    s = slopes(episodes(np.random.default_rng(0), effect=0))
    assert s["preregistered"] > 0.3
    assert max(abs(s[x]) for x in ("allowing for type", "moved only", "not moved only")) < 0.12


def test_a_real_link_survives():
    s = slopes(episodes(np.random.default_rng(1), effect=0.5))
    for x in ("allowing for type", "moved only", "not moved only"):
        assert abs(s[x] - 0.5) < 0.12


def test_k_30_is_left_out_of_the_slopes():
    e = episodes(np.random.default_rng(2), effect=0.5)
    wild = dict(k=30, moved=[True, False] * 50, gap_error=[9.0, 0.0] * 50, success=[True, False] * 50)
    assert slopes(e + [wild]) == slopes(e)


def test_gap_table_separates_types_and_counts_errors_over_the_tolerance():
    e = [dict(k=k, moved=[True, True, False, False], gap_error=[0.01, 0.05, 0.02, 0.02], success=[1, 0, 1, 1]) for k in (8, 12, 16)]
    t = gap_table(e)
    assert np.isclose(t["moved"]["mean"], 0.03) and np.isclose(t["moved"]["over_tolerance"], 0.5)
    assert np.isclose(t["not_moved"]["mean"], 0.02) and t["not_moved"]["over_tolerance"] == 0


def test_the_probe_finds_positions_a_linear_probe_cannot():
    g = torch.Generator().manual_seed(0)
    mix = torch.randn(4, 32, generator=g)

    def sample():
        truth = torch.rand(512, 4, generator=g)
        return torch.sin(3 * truth @ mix), truth

    probe = fit_probe(sample, 32, steps=800, device="cpu")
    h, truth = sample()
    with torch.no_grad():
        mine = (probe(h) - truth).abs().mean()
        x = torch.cat([h, torch.ones(len(h), 1)], 1)
        linear = (x @ torch.linalg.lstsq(x, truth).solution - truth).abs().mean()
    assert mine < 0.02 and mine < linear
