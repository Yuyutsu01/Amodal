"""Save example frames to results/episodes.png.   py -3.11 show_episodes.py"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from permanence.corridor import CONTACT, CorridorTask
from permanence.drawer import CELL_Y, OBJECT_X, DrawerTask

K, SCALE, SHOW = 8, 2, (0, 5, 6, 9, 13, 16, 19, 25)


def play(task, i, act):
    frames = {0: task.observe()[i]}
    while not task.done:
        frames[task.t] = task.step(act(task))[i]
    return [frames[t] for t in SHOW] + [task.render(closed=False)[i]]


def seek_cell(task):
    return (np.array([[OBJECT_X, CELL_Y[c]] for c in task.cell]) - task.agent) / 0.06


def seek_object(task):
    return np.stack([(task.xo - CONTACT - task.xa) / 0.06, np.zeros(task.n)], 1)


rows = [("A top", play(DrawerTask(1, K, 0, cells=[1]), 0, seek_cell)),
        ("A bottom", play(DrawerTask(1, K, 0, cells=[0]), 0, seek_cell))]
which = CorridorTask(20, K, 3).moved
for name, i in (("B moved", which.argmax()), ("B not moved", (~which).argmax())):
    rows.append((name, play(CorridorTask(20, K, 3), i, seek_object)))

cell, left, top = 64 * SCALE + 6, 80, 18
sheet = Image.new("RGB", (left + cell * (len(SHOW) + 1), top + cell * len(rows)), "white")
pen = ImageDraw.Draw(sheet)
for c, title in enumerate([f"t={t}" for t in SHOW] + ["end, lid off"]):
    pen.text((left + c * cell, 4), title, fill="black")
for r, (name, frames) in enumerate(rows):
    pen.text((4, top + r * cell + 55), name, fill="black")
    for c, f in enumerate(frames):
        sheet.paste(Image.fromarray(f).resize((64 * SCALE,) * 2, Image.NEAREST), (left + c * cell, top + r * cell))
Path("results").mkdir(exist_ok=True)
sheet.save("results/episodes.png")
