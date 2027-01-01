"""Train one model.   py -3.11 train.py --variant ac --seed 1000

The variants are listed in permanence/models.py. Two models with the same seed train on the same
episodes, so they can be compared seed by seed.
Writes runs/<variant>-<seed>.pt and .json. The readouts are trained alongside on detached
features, so they cannot shape the model.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from permanence.data import distinct_frames, sample_batch, sample_reveal
from permanence.drawer import PEEK
from permanence.models import EMBED, STATE, VARIANTS, WorldModel, given_actions, readout, regulariser
from permanence.probes import evaluate
from permanence.torch_render import render

PIXEL_WEIGHT = 100  # puts pixel error on the scale of the latent terms


def to_device(b, dev):
    """Distinct frames, the index that rebuilds (n, T) from them, actions, lid state and truth."""
    put = lambda x, t: torch.as_tensor(x, dtype=t).to(dev, non_blocking=True)
    n, T = b.closed.shape
    keep, back = distinct_frames(b)
    pick = lambda x: x.reshape(n * T, -1)[keep]
    corridor = np.broadcast_to(b.corridor[:, None], (n, T))
    frames = render(put(pick(b.agent), torch.float64), put(pick(b.obj), torch.float64),
                    put(pick(corridor)[:, 0], torch.bool), put(pick(b.closed)[:, 0], torch.bool))
    truth = put(np.concatenate([b.agent, b.obj], -1), torch.float32)
    return frames, put(back.reshape(n, T), torch.long), put(b.action, torch.float32), put(b.closed, torch.bool), truth


def prediction_errors(pred, z, closed):
    """Mean squared error for the reveal, closed-lid and peek frames, averaged separately.

    A reveal is one frame per episode and the only one that rewards memory. Pooled with the five
    still peek frames, it was barely learned.
    """
    err = (pred.float() - z[:, 1:].float()).pow(2).mean(-1)
    shut = closed[:, 1:-1]
    mean = lambda e, m: (e * m).sum() / m.sum().clamp(min=1)
    return dict(reveal=err[:, -1].mean(), closed=mean(err[:, :-1], shut), peek=mean(err[:, :-1], ~shut))


def prediction_loss(pred, z, closed, reveal_weight):
    """Total prediction loss. Weight on the reveal beyond 1 does not pull on the target embedding.

    If it did, the encoder would drop whatever is hard to predict. Weight 0 removes the reveal.
    """
    e = prediction_errors(pred, z, closed)
    if reveal_weight == 0:
        return e["closed"] + e["peek"]
    extra = prediction_errors(pred, z.detach(), closed)["reveal"]
    return e["reveal"] + e["closed"] + e["peek"] + (reveal_weight - 1) * extra


def pixel_error(image, frames):
    """Mean squared error between a decoded image (-1..1) and uint8 frames."""
    return (image.float() - (frames.float() / 127.5 - 1)).pow(2).mean()


def reconstruction_losses(model, z, pred, frames, index, closed, reveal_weight, rng):
    """Pixels shape the encoder. The predictor learns pixels too, and where the encoder puts them.

    The latent term has a detached target. It only keeps predictions in the encoder's own space,
    which imagining and the readout both need. Decoding every frame would not fit in memory, so
    each episode gives its reveal, one hidden frame and one peek frame.
    """
    n, T = closed.shape
    rows = torch.arange(n, device=z.device)
    times = [(np.full(n, T - 1), reveal_weight), (rng.integers(1, PEEK, n), 1)]
    if T - 1 > PEEK:
        times.append((rng.integers(PEEK, T - 1, n), 1))
    auto, ahead = 0, 0
    for t, weight in times:
        t = torch.as_tensor(t, device=z.device)
        target = frames[index[rows, t]]
        auto = auto + pixel_error(model.decoder(z[rows, t]), target)
        ahead = ahead + weight * pixel_error(model.decoder(pred[rows, t - 1]), target)
    return dict(autoencode=PIXEL_WEIGHT * auto, pixels=PIXEL_WEIGHT * ahead,
                predict=prediction_loss(pred, z.detach(), closed, reveal_weight))


def losses(model, heads, frames, index, action, closed, truth, rng, extra, reveal_weight):
    """Returns the terms to add up, and separate numbers for the log.

    extra is a second random stream for choices only some variants make. Without it, those
    variants would go on to train on different episodes.
    """
    n, T = closed.shape
    variant, tracker = model.variant, model.is_tracker
    # Tasks alternate by row, so an even shift keeps the shuffled actions within the task.
    action = given_actions(variant, action, 2 * int(extra.integers(1, n // 2)))
    imagine = torch.as_tensor(rng.random(n) < 0.5, device=frames.device)
    z = model.encode(frames)[index]
    h = model.roll(z, action, imagine, blank=tracker)
    out, shown = {}, {}
    if tracker:
        out["track"] = 100 * F.mse_loss(model.track(h).float(), truth[:, 1:])
    else:
        pred = model.predict(h, ~closed[:, 1:])
        if variant == "reconstruction":
            out.update(reconstruction_losses(model, z, pred, frames, index, closed, reveal_weight, extra))
        else:
            out["predict"] = prediction_loss(pred, z, closed, 0 if variant == "no-reveal" else reveal_weight)
        shown = {k: v.detach() for k, v in prediction_errors(pred, z, closed).items()}
        # One peek frame and the reveal per episode. Closed corridor frames are all one image.
        seen = torch.cat([z[:, 0][~closed[:, 0]], z[:, -1]])
        # It and the readout use the reveal frame in every variant. Neither rewards memory.
        (shown if variant == "reconstruction" else out)["reg"] = regulariser(seen)
        zd = z.detach().float()
        visible = torch.stack([~closed[:, 0], ~closed[:, -1]], 1)
        read = heads["reveal"](zd[:, [0, -1]])
        out["readout"] = 100 * (read - truth[:, [0, -1]]).pow(2).mean(-1)[visible].mean()
        out["state_probe"] = 100 * F.mse_loss(heads["state"](h.detach().float()), truth[:, 1:])
    return out, shown


@torch.no_grad()
def visible_error(model, head, dev, seed=77, n=2000):
    """Mean absolute readout error, per coordinate, on real frames with the lid open."""
    out = []
    for reveal in (1, 12, 25):
        frames, index, _, _, truth = to_device(sample_batch(np.random.default_rng(seed + reveal), n, reveal), dev)
        out.append((head(model.encode(frames[index[:, -1]]).float()) - truth[:, -1]).abs())
    return torch.cat(out).mean(0).tolist()


def train(variant, seed, steps, batch, lr, reg, reveal_weight, save, eval_n=1000, log_every=500):
    dev, tracker = "cuda", variant == "tracker"
    torch.cuda.set_per_process_memory_fraction(0.85)  # fail or free cache rather than spill to system memory
    torch.manual_seed(seed)
    rng, extra = np.random.default_rng(seed), np.random.default_rng([seed, 1])
    model = WorldModel(variant).to(dev, memory_format=torch.channels_last)
    heads = {"reveal": readout(EMBED).to(dev), "state": torch.nn.Linear(STATE, 4).to(dev)}
    groups = [dict(params=model.parameters(), lr=lr, weight_decay=1e-4),
              dict(params=[p for m in heads.values() for p in m.parameters()], lr=2e-3, weight_decay=0)]
    opt = torch.optim.AdamW(groups, fused=True)
    schedule = lambda s: min(1, (s + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    log, start = [], time.time()
    for s in range(steps):
        data = to_device(sample_batch(rng, batch, sample_reveal(rng)), dev)
        with torch.autocast("cuda", torch.bfloat16):
            parts, shown = losses(model, heads, *data, rng, extra, reveal_weight)
        opt.zero_grad(set_to_none=True)
        sum(v * (reg if k == "reg" else 1) for k, v in parts.items()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s % log_every == 0 or s == steps - 1:
            entry = dict(step=s, minutes=round((time.time() - start) / 60, 2), **{k: float(v.detach()) for k, v in {**parts, **shown}.items()})
            if not tracker:
                with torch.no_grad():
                    z = model.encode(data[0][data[1][:, 0]]).float()
                    e = torch.linalg.svdvals(z - z.mean(0)).pow(2)
                    entry.update(std=float(z.std(0).mean()), rank=float((e.sum() ** 2) / e.pow(2).sum()))
            log.append(entry)
            print(json.dumps({k: round(v, 4) for k, v in entry.items()}), flush=True)
    save(model, heads)  # before evaluation, so a failure there loses nothing
    model.eval()
    torch.cuda.empty_cache()
    use = {"track": ("state", model.track)} if tracker else {"reveal": ("reveal", heads["reveal"]), "state": ("state", heads["state"])}
    result = dict(variant=variant, seed=seed, steps=steps, batch=batch, lr=lr, reg=reg, reveal_weight=reveal_weight, minutes=(time.time() - start) / 60, log=log,
                  visible_error=None if tracker else visible_error(model, heads["reveal"], dev),
                  scores=evaluate(model, use, dev, n=eval_n))
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--reg", type=float, default=10.0, help="weight of the anti-collapse term")
    p.add_argument("--reveal-weight", type=float, default=5.0)
    p.add_argument("--out", default="runs")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = out / f"{a.variant}-{a.seed}"
    save = lambda model, heads: torch.save(
        dict(model=model.state_dict(), heads={k: h.state_dict() for k, h in heads.items()}, args=vars(a)), f"{name}.pt")
    result = train(a.variant, a.seed, a.steps, a.batch, a.lr, a.reg, a.reveal_weight, save)
    Path(f"{name}.json").write_text(json.dumps(result, indent=1))
    for r in result["scores"]:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    print("visible-frame readout error (agent x, y, object x, y):", result["visible_error"])


if __name__ == "__main__":
    main()
