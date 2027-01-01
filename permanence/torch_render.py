"""GPU copy of the environment renderer. Tests require it to match render.py bit for bit."""
import torch

from .corridor import AGENT_R, LID_BOX as CORRIDOR_LID, OBJECT_R
from .drawer import DIVIDER, LID_BOX as DRAWER_LID
from .render import AGENT_RGB, BACKGROUND, LID, OBJECT_RGB, SIZE, WALL


def render(agent, obj, corridor, closed):
    """agent, obj: (N, 2) positions. corridor, closed: (N,) bool. Returns uint8 (N, 3, 64, 64)."""
    dev = agent.device
    c = (torch.arange(SIZE, device=dev, dtype=torch.float64) + 0.5) / SIZE
    px, py = c[None, None, :], c.flip(0)[None, :, None]
    disc = lambda p, r: (px - p[:, 0, None, None]) ** 2 + (py - p[:, 1, None, None]) ** 2 <= r**2
    box = lambda b: (px >= b[0]) & (px <= b[1]) & (py >= b[2]) & (py <= b[3])
    cor, shut = corridor[:, None, None], closed[:, None, None]
    img = torch.full((len(agent), 3, SIZE, SIZE), BACKGROUND, dtype=torch.uint8, device=dev)

    def paint(mask, rgb):
        for i, v in enumerate(rgb):
            img[:, i].masked_fill_(mask, v)

    agent_disc = disc(agent.double(), AGENT_R)
    paint(disc(obj.double(), OBJECT_R), OBJECT_RGB)
    paint(agent_disc & cor, AGENT_RGB)
    paint(box(CORRIDOR_LID) & cor & shut, (LID,) * 3)
    paint(box(DIVIDER) & ~cor, (WALL,) * 3)
    paint(box(DRAWER_LID) & ~cor & shut, (LID,) * 3)
    paint(agent_disc & ~cor, AGENT_RGB)
    return img
