"""One trunk for every variant: a small CNN encoder and a recurrent predictor.

State h[t+1] is computed from h[t], the frame embedding at t and the action at t. It carries the
belief. The lid token enters only the prediction head, so we can ask "what would you see if the
lid opened now?" at any time without changing the belief.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .drawer import PEEK

EMBED, STATE = 128, 640

VARIANTS = (
    "ac",  # true actions, latent prediction: the model under test
    "no-action",  # actions are always zero
    "shuffled-action",  # actions come from another episode
    "no-reveal",  # never rewarded for predicting what is there when the lid reopens
    "reconstruction",  # trained on pixels through a decoder, no anti-collapse term
    "tracker",  # trained on true positions: the ceiling
)


def given_actions(variant, action, shift):
    """The actions a variant is shown, in training and evaluation alike. action: (n, T - 1, 2).

    shift says how many rows away the shuffled-action model's source episode is.
    """
    if variant == "no-action":
        return torch.zeros_like(action)
    return action.roll(shift, 0) if variant == "shuffled-action" else action


class WorldModel(nn.Module):
    def __init__(self, variant="ac"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.is_tracker = variant == "tracker"
        c = (3, 32, 64, 128, 128)
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(c[i], c[i + 1], 4, 2, 1), nn.GroupNorm(8, c[i + 1]), nn.SiLU()]
        self.encoder = nn.Sequential(*layers, nn.Flatten(), nn.Linear(128 * 16, 256), nn.SiLU(), nn.Linear(256, EMBED))
        self.inputs = nn.Sequential(nn.Linear(EMBED + 2, 384), nn.SiLU())
        self.cell = nn.GRUCell(384, STATE)
        self.head = nn.Sequential(nn.Linear(STATE + 1, 512), nn.SiLU(), nn.Linear(512, EMBED))
        self.track = nn.Linear(STATE, 4)  # used by the supervised tracker only
        if variant == "reconstruction":
            self.decoder = decoder()

    def encode(self, frames):
        """uint8 frames (..., 3, 64, 64) to embeddings (..., EMBED)."""
        flat = frames.reshape(-1, *frames.shape[-3:])
        chunks = (flat,) if torch.is_grad_enabled() else flat.split(1024)  # evaluation batches are large
        z = [self.encoder((c.float() / 127.5 - 1).contiguous(memory_format=torch.channels_last)) for c in chunks]
        return torch.cat(z).view(*frames.shape[:-3], EMBED)

    def step(self, h, z, action):
        return self.cell(self.inputs(torch.cat([z, action], -1)).float(), h.float())

    def predict(self, h, is_open):
        return self.head(torch.cat([h, is_open[..., None].to(h.dtype)], -1))

    def roll(self, z, action, imagine, blank=False):
        """States h[1..T-1], shape (n, T-1, STATE).

        Where imagine is true, embeddings after the peek are replaced by the model's own
        prediction of a closed-lid frame, or by zeros if blank (for the supervised tracker).
        """
        h = z.new_zeros(len(z), STATE, dtype=torch.float32)
        shut = torch.zeros(len(z), dtype=torch.bool, device=z.device)
        out = []
        for t in range(action.shape[1]):
            x = z[:, t]
            if t >= PEEK:
                own = torch.zeros_like(x) if blank else self.predict(h, shut).to(x.dtype)
                x = torch.where(imagine[:, None], own, x)
            h = self.step(h, x, action[:, t])
            out.append(h)
        return torch.stack(out, 1)


def regulariser(z):
    """Variance and covariance terms that stop embeddings collapsing (VICReg)."""
    z = z.float() - z.float().mean(0)
    variance = F.relu(1 - (z.var(0) + 1e-4).sqrt()).mean()
    cov = z.T @ z / (len(z) - 1)
    off = cov - torch.diag(cov.diagonal())
    return variance + off.pow(2).sum() / z.shape[1] / 25


def decoder():
    """Embedding to image, the encoder in reverse. Pixels are scaled to -1..1."""
    c = (128, 128, 64, 32, 3)
    layers = [nn.Linear(EMBED, 256), nn.SiLU(), nn.Linear(256, 128 * 16), nn.Unflatten(1, (128, 4, 4))]
    for i in range(4):
        layers += [nn.GroupNorm(8, c[i]), nn.SiLU(), nn.ConvTranspose2d(c[i], c[i + 1], 4, 2, 1)]
    return nn.Sequential(*layers)


def readout(inputs):
    """Reads agent x, y and object x, y from an embedding."""
    return nn.Sequential(nn.Linear(inputs, 256), nn.SiLU(), nn.Linear(256, 4))
