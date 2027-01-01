"""Direct rasterisation to 64 x 64 RGB. No antialiasing, so hidden means hidden."""
import numpy as np

SIZE = 64
BACKGROUND, WALL, LID = 235, 60, 120
OBJECT_RGB, AGENT_RGB = (200, 40, 40), (40, 60, 200)

_c = (np.arange(SIZE) + 0.5) / SIZE
PX, PY = np.meshgrid(_c, _c[::-1])  # row 0 is the top of the world


def blank(n):
    return np.full((n, SIZE, SIZE, 3), BACKGROUND, np.uint8)


def draw_disc(img, x, y, radius, rgb, where=None):
    x, y = (np.broadcast_to(np.asarray(v, float), len(img))[:, None, None] for v in (x, y))
    mask = (PX - x) ** 2 + (PY - y) ** 2 <= radius**2
    if where is not None:
        mask &= np.asarray(where)[:, None, None]
    img[mask] = rgb


def draw_box(img, x0, x1, y0, y1, value, where=None):
    mask = (PX >= x0) & (PX <= x1) & (PY >= y0) & (PY <= y1)
    rows = slice(None) if where is None else np.flatnonzero(where)
    sub = img[rows]
    sub[:, mask] = value
    img[rows] = sub
