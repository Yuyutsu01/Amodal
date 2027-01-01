"""Each leak check must pass on the real task and catch a deliberately planted leak."""
import numpy as np

from permanence import leakchecks as lc
from permanence.corridor import CorridorTask
from permanence.drawer import DrawerTask


class FaintObjectDrawer(DrawerTask):
    """Leak: one pixel of the lid is one grey level darker over the object."""

    def render(self, closed):
        img = super().render(closed)
        if closed:
            img[self.cell == 1, 16, 50, 0] -= 1
        return img


class EarlyRevealCorridor(CorridorTask):
    """Leak: the lid flickers open for one hidden frame."""

    def observe(self):
        return self.render(closed=self.t >= 6 and self.t != 9)


class BiasedDrawer(DrawerTask):
    """Leak: the top cell is more likely."""

    def __init__(self, n, k, seed, **kw):
        super().__init__(n, k, seed, cells=np.random.default_rng(seed).random(n) < 0.6, **kw)


def test_drawer_pixels():
    assert lc.drawer_pixels_differing(DrawerTask, k=4, n=100) == 0
    assert lc.drawer_pixels_differing(FaintObjectDrawer, k=4, n=100) > 0


def test_corridor_pixels():
    assert lc.corridor_pixels_differing(CorridorTask, k=8, n=100) == 0
    assert lc.corridor_pixels_differing(EarlyRevealCorridor, k=8, n=100) > 0


def test_cell_balance_z_score():
    assert abs(lc.cell_balance_z(DrawerTask, n=20000)) < 4
    assert abs(lc.cell_balance_z(BiasedDrawer, n=20000)) > 4


def test_replay():
    assert lc.replays_bitwise(DrawerTask, k=4) and lc.replays_bitwise(CorridorTask, k=8)
    seeds = iter(range(100))
    assert not lc.replays_bitwise(lambda n, k, seed: CorridorTask(n, k, next(seeds)), k=8)


def test_uniformity_distance():
    rng = np.random.default_rng(0)
    assert lc.uniform_ks(rng.uniform(2, 3, 5000), 2, 3) < 1.95
    assert lc.uniform_ks(rng.beta(2, 2, 5000) + 2, 2, 3) > 1.95


def test_vision_free_ceiling_uses_actions_but_not_the_peek():
    # Moved: the furthest point gives the answer exactly, so a blind policy can be perfect.
    furthest, contact = np.linspace(0, 0.3, 4000), np.linspace(0, 0.3, 4000)
    assert lc.vision_free_ceiling(furthest, contact) > 0.95
    # Contact unrelated to the actions and spread over 10 tolerance windows: about 1 in 10.
    contact = np.random.default_rng(0).uniform(0, 0.6, 4000)
    assert 0.07 < lc.vision_free_ceiling(furthest, contact) < 0.14
