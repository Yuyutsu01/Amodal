"""LeWorldModel's published design, trained on our tasks.

The model code is the authors' own, unchanged, in third_party/lewm. This file supplies the sizes,
the lid signal and the interface that our frozen scoring and planning code expects. The released
weights are not used: they have no lid signal and come from other environments.

LeWorldModel has no recurrent state. What it knows is the last few frames and actions, so its
"state" here is that window, laid out flat.
"""
import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
from transformers import ViTConfig, ViTModel

from permanence.render import LID

DIM = 192
SLOT = DIM + 4  # one remembered step: embedding, lid-open flag, action x and y, in-use flag
CONTEXT = {"short": 3, "long": 35}  # steps remembered: as published, or a whole episode


def _published(name):
    spec = importlib.util.spec_from_file_location(f"lewm_{name}", Path(__file__).parent / "third_party/lewm" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_parts = _published("module")
SIGReg = _parts.SIGReg


class LeWM(nn.Module):
    """Embeddings here are (..., DIM + 1): LeWorldModel's embedding and whether the lid is open."""
    is_tracker, variant = False, "ac"  # it is shown the true actions, like our "ac" model

    def __init__(self, context):
        super().__init__()
        self.context = context
        vit = ViTConfig(hidden_size=DIM, num_hidden_layers=12, num_attention_heads=3, intermediate_size=4 * DIM,
                        image_size=64, patch_size=8)
        mlp = lambda: _parts.MLP(DIM, 2048, DIM, norm_fn=nn.BatchNorm1d)
        self.jepa = _published("jepa").JEPA(
            encoder=ViTModel(vit, add_pooling_layer=False),
            predictor=_parts.ARPredictor(num_frames=context, input_dim=DIM, hidden_dim=DIM, output_dim=DIM, depth=6,
                                         heads=16, mlp_dim=2048, dim_head=64, dropout=0.1),
            action_encoder=_parts.Embedder(input_dim=3, emb_dim=DIM), projector=mlp(), pred_proj=mlp())
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1), persistent=False)

    def encode(self, frames):
        """uint8 frames (..., 3, 64, 64) to (..., DIM + 1)."""
        flat = frames.reshape(-1, *frames.shape[-3:])
        chunks = (flat,) if torch.is_grad_enabled() else flat.split(1024)
        z = torch.cat([self.jepa.encode({"pixels": ((c.float() / 255 - self.mean) / self.std)[:, None]})["emb"][:, 0]
                       for c in chunks]).float()
        is_open = ~(flat[:, 0] == LID).flatten(1).any(1)  # only the lid has this grey
        return torch.cat([z, is_open[:, None].float()], -1).view(*frames.shape[:-3], DIM + 1)

    def _forward(self, emb, condition):
        return self.jepa.predict(emb, self.jepa.action_encoder(condition)).float()

    def windows(self, z, action):
        """Every training window. Returns predictions (n, S, W, DIM) and the frame each one predicts (S, W).

        z: (n, T, DIM + 1). The lid flag given with each action is that of the frame being predicted.
        """
        n, steps = action.shape[:2]
        W = min(self.context, steps)
        index = torch.arange(steps - W + 1, device=z.device)[:, None] + torch.arange(W, device=z.device)
        condition = torch.cat([action, z[:, 1:, -1:]], -1)
        cut = lambda x: x[:, index].flatten(0, 1)
        return self._forward(cut(z[:, :-1, :DIM]), cut(condition)).view(n, len(index), W, DIM), index + 1

    def step(self, h, z, action):
        """Remember one more frame and action, dropping the oldest if the window is full."""
        h = h.view(len(h), self.context, SLOT)
        used = int(h[0, :, -1].sum())
        new = torch.cat([z.float(), action.float(), torch.ones_like(action[:, :1])], -1)
        if used == self.context:
            return torch.cat([h[:, 1:], new[:, None]], 1).flatten(1)
        h = h.clone()
        h[:, used] = new
        return h.flatten(1)

    def predict(self, h, is_open):
        """The next embedding, if the lid were open or closed. h: (..., context * SLOT)."""
        w = h.reshape(-1, self.context, SLOT)
        flag = is_open.reshape(-1, 1).float()
        out = torch.empty(len(w), DIM, device=h.device)
        lengths = w[:, :, -1].sum(1).long()
        for used in lengths.unique().tolist():
            for rows in (lengths == used).nonzero()[:, 0].split(8192):
                x = w[rows, :used]
                lid = torch.cat([x[:, 1:, DIM], flag[rows]], 1)
                out[rows] = self._forward(x[..., :DIM], torch.cat([x[..., DIM + 1:DIM + 3], lid[..., None]], -1))[:, -1]
        return torch.cat([out, flag], -1).view(*h.shape[:-1], DIM + 1)

    def roll(self, z, action, imagine, blank=False):
        """States after each action, as in permanence.models. Where imagine is true, frames after the peek are its own."""
        from permanence.drawer import PEEK
        h, out = z.new_zeros(len(z), self.context * SLOT), []
        shut = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        for t in range(action.shape[1]):
            x = z[:, t]
            if t >= PEEK and imagine.any():
                x = torch.where(imagine[:, None], self.predict(h, shut), x)
            h = self.step(h, x, action[:, t])
            out.append(h)
        return torch.stack(out, 1)


class _Embedding(nn.Module):
    def forward(self, z):
        return z[..., :DIM]


def reader():
    """Reads agent x, y and object x, y. The same readout as our models, without the lid flag."""
    from permanence.models import readout
    return nn.Sequential(_Embedding(), *readout(DIM))
