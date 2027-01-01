"""Read a model's belief about the hidden object in the real evaluation episodes."""
import numpy as np
import torch

from .corridor import CONTACT, CorridorTask
from .drawer import PEEK, DrawerTask
from .metrics import position_gains
from .models import given_actions


def play_script(task):
    """Frames 0 .. 5 + k and the k + 5 applied actions, up to the moment the agent may act."""
    frames = [task.observe()]
    while not task.can_act:
        frames.append(task.step(np.zeros((task.n, 2))))
    return np.stack(frames, 1), np.stack(task.applied_actions, 1)


def corridor_truth(n, k, seed):
    task = CorridorTask(n, k, seed)
    play_script(task)
    return task


def drawer_accuracy(object_y, cell):
    return float(((object_y > 0.5) == (cell == 1)).mean())


def corridor_scores(decoded_xo, task):
    gains = position_gains(decoded_xo, task.xo_start, task.xa_start, task.xo - task.xo_start, task.xa - task.xa_start)
    err = np.abs(decoded_xo - task.xo)
    return dict(**gains, error_moved=float(err[task.moved].mean()),
                error_not_moved=float(err[~task.moved].mean()))


@torch.no_grad()
def decode(model, heads, frames, actions, imagine, device, chunk=250):
    """Decode (agent x, y, object x, y) at the last step, by each head.

    heads maps a name to ("reveal" or "state", module). A reveal head reads the model's
    prediction of the frame with the lid open; a state head reads the recurrent state.
    """
    out = {name: [] for name in heads}
    actions = given_actions(model.variant, torch.as_tensor(actions), 1)
    for i in range(0, len(frames), chunk):
        f = torch.tensor(frames[i:i + chunk], device=device).permute(0, 1, 4, 2, 3)
        a = actions[i:i + chunk].to(device, torch.float32)
        mask = torch.full((len(f),), imagine, device=device)
        h = model.roll(model.encode(f), a, mask, blank=model.is_tracker)[:, -1]
        seen = model.predict(h, torch.ones(len(h), dtype=torch.bool, device=device))
        for name, (kind, head) in heads.items():
            out[name].append(head(seen if kind == "reveal" else h).float().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def evaluate(model, heads, device, n=1000, seed=10_000, drawer_ks=(1, 4, 8, 16, 30), corridor_ks=(8, 12, 16, 30)):
    """Scores by head, regime and k on fresh evaluation episodes."""
    rows = []
    for k in drawer_ks:
        for informative in (True, False) if k == 8 else (True,):
            task = DrawerTask(n, k, seed + k, informative=informative)
            f, a = play_script(task)
            for regime in ("observed", "imagined"):
                for head, p in decode(model, heads, f, a, regime == "imagined", device).items():
                    err = np.linalg.norm(p[:, 2:] - task.object_xy, axis=1).mean()
                    rows.append(dict(task="A", k=k, informative=informative, regime=regime, head=head,
                                     accuracy=drawer_accuracy(p[:, 3], task.cell), error=float(err)))
    for k in corridor_ks:
        task = CorridorTask(n, k, seed + k)
        f, a = play_script(task)
        for regime in ("observed", "imagined"):
            for head, p in decode(model, heads, f, a, regime == "imagined", device).items():
                rows.append(dict(task="B", k=k, regime=regime, head=head, **corridor_scores(p[:, 2], task),
                                 agent_error=float(np.abs(p[:, 0] - task.xa).mean())))
    return rows
