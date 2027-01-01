"""Plan with a trained model. Same planner and settings as the oracle; only the belief differs.

The model watches the closed-lid frames up to the moment the agent may act. Each candidate plan is
then imagined to the end, the lid is opened in imagination, and the positions read from that
image give the plan's cost. The model never sees the object again.
"""
import numpy as np
import torch

from .corridor import CONTACT, CorridorTask
from .policies import _replan_to_the_end
from .probes import play_script

CAN_PLAN = ("ac", "no-reveal", "reconstruction", "tracker")  # the others are not told the true actions


def _images(frames, device):
    return torch.as_tensor(frames, device=device).movedim(-1, -3)


class Belief:
    """A model's running state during one batch of episodes, in the observed regime."""

    @torch.no_grad()
    def __init__(self, model, head, task, device):
        self.model, self.head, self.device = model, head, device
        frames, actions = play_script(task)
        z = model.encode(_images(frames, device))
        a = torch.as_tensor(actions, dtype=torch.float32, device=device)
        observe = torch.zeros(task.n, dtype=torch.bool, device=device)
        self.h = model.roll(z, a, observe, blank=model.is_tracker)[:, -1]
        self.z = z[:, -1]  # the current frame, which the state has not absorbed yet

    @torch.no_grad()
    def update(self, task):
        """Take in the last applied action and the frame that followed it."""
        a = torch.as_tensor(task.applied_actions[-1], dtype=torch.float32, device=self.device)
        self.h = self.model.step(self.h, self.z, a)
        self.z = self.model.encode(_images(task.observe(), self.device))

    def _open(self, h, is_open):
        return self.model.predict(h, torch.full(h.shape[:-1], is_open, dtype=torch.bool, device=h.device))

    def _positions(self, h):
        """Agent x, y and object x, y. The tracker states them; the others imagine a reveal."""
        return (self.model.track(h) if self.model.is_tracker else self.head(self._open(h, True))).float()

    @torch.no_grad()
    def read(self):
        return self._positions(self.h).cpu()

    @torch.no_grad()
    def imagine(self, plans):
        """Positions at the end of each plan. plans: (n, samples, horizon, 2)."""
        n, samples, horizon, _ = plans.shape
        a = torch.as_tensor(plans, dtype=torch.float32, device=self.device).reshape(n * samples, horizon, 2)
        h, x = (v.repeat_interleave(samples, 0) for v in (self.h, self.z))
        for t in range(horizon):
            h = self.model.step(h, x, a[:, t])
            if t + 1 < horizon:
                x = torch.zeros_like(x) if self.model.is_tracker else self._open(h, False)
        return self._positions(h).reshape(n, samples, 4).cpu()


def plan_with_model(model, head, task, rng, device):
    """Play one batch of episodes. Returns success and the belief errors when control begins.

    error is the object's position error. gap_error (corridor only) is the error in the distance
    from agent to object, which is what the corridor task depends on.
    """
    if model.variant not in CAN_PLAN:
        raise ValueError(f"the {model.variant} model is not told the true actions, so it cannot rank plans")
    belief = Belief(model, head, task, device)
    start = belief.read().numpy()
    corridor = isinstance(task, CorridorTask)
    gap_error = None
    if corridor:
        error = np.abs(start[:, 2] - task.xo)
        gap_error = np.abs((start[:, 2] - start[:, 0]) - (task.xo - task.xa))
    else:
        error = np.linalg.norm(start[:, 2:] - task.object_xy, axis=1)

    def cost(actions):
        if not corridor:
            p = belief.imagine(actions).numpy()
            return np.linalg.norm(p[..., :2] - p[..., 2:], axis=-1)
        p = belief.imagine(np.concatenate([actions, np.zeros_like(actions)], -1)).numpy()
        gap = p[..., 2] - CONTACT - p[..., 0]
        shove = p[..., 2] - start[:, None, 2]
        # A model may imagine the agent passing through the object. That must cost as much as
        # stopping short, or a plan could reach the object by overshooting it.
        return np.abs(gap) + np.maximum(shove, 0)

    success = _replan_to_the_end(task, 1 if corridor else 2, cost, rng, lambda _: belief.update(task))
    return dict(success=success, error=error, gap_error=gap_error, decoded=start)
