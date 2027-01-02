"""Train LeWorldModel's design on our tasks.   py -3.11 train_lewm.py --memory long --seed 1000

Same episodes, reveal weighting and readout as train.py. The prediction target, regulariser and its
weight are LeWorldModel's. Writes runs/lewm/<memory>-<seed>.pt and .json.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from lewm import CONTEXT, DIM, LeWM, SIGReg, reader
from permanence.data import sample_batch, sample_reveal
from permanence.probes import evaluate
from train import to_device, visible_error

SIGREG_WEIGHT = 0.09  # as published


def window_loss(pred, target, z, closed, reveal_weight):
    """Our loss (train.prediction_loss) over windows. pred: (n, S, W, DIM), target: (S, W) frame numbers."""
    last, hidden = target == z.shape[1] - 1, closed[:, target]

    def parts(goal):
        err = (pred.float() - goal[:, target].float()).pow(2).mean(-1)
        mean = lambda m: (err * m).sum() / m.sum().clamp(min=1)
        return mean(last.expand_as(hidden)), mean(hidden & ~last), mean(~hidden & ~last)

    reveal, shut, peek = parts(z)
    return reveal + shut + peek + (reveal_weight - 1) * parts(z.detach())[0]


def lewm_losses(model, head, frames, index, action, closed, truth, reveal_weight, sigreg_weight=SIGREG_WEIGHT):
    z = model.encode(frames)[index]
    pred, target = model.windows(z, action)
    emb = z[..., :DIM]
    out = dict(predict=window_loss(pred, target, emb, closed, reveal_weight))
    # One peek frame and the reveal per episode, as in train.py: closed corridor frames are all one image.
    seen = torch.cat([emb[:, 0][~closed[:, 0]], emb[:, -1]])
    with torch.autocast(z.device.type, enabled=False):
        out["sigreg"] = sigreg_weight * SIGReg().to(z.device)(seen.float()[None])
    visible = torch.stack([~closed[:, 0], ~closed[:, -1]], 1)
    read = head(z.detach()[:, [0, -1]])
    out["readout"] = 100 * (read.float() - truth[:, [0, -1]]).pow(2).mean(-1)[visible].mean()
    shown = dict(reveal=(pred[:, -1, -1] - emb[:, -1]).pow(2).mean().detach(), std=seen.detach().std(0).mean())
    return out, shown


def train(memory, seed, steps, batch, lr, reveal_weight, sigreg_weight, save, log_every=500):
    dev = "cuda"
    torch.cuda.set_per_process_memory_fraction(0.9)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model, head = LeWM(CONTEXT[memory]).to(dev), reader().to(dev)
    opt = torch.optim.AdamW([dict(params=model.parameters(), lr=lr, weight_decay=1e-3),
                             dict(params=head.parameters(), lr=2e-3, weight_decay=0)], fused=True)
    schedule = lambda s: min(1, (s + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * s / steps)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule)
    log, start = [], time.time()
    for s in range(steps):
        data = to_device(sample_batch(rng, batch, sample_reveal(rng)), dev)
        with torch.autocast("cuda", torch.bfloat16):
            parts, shown = lewm_losses(model, head, *data, reveal_weight, sigreg_weight)
        opt.zero_grad(set_to_none=True)
        sum(parts.values()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if s % log_every == 0 or s == steps - 1:
            log.append(dict(step=s, minutes=round((time.time() - start) / 60, 2), **{k: float(v) for k, v in {**parts, **shown}.items()}))
            print(json.dumps({k: round(v, 4) for k, v in log[-1].items()}), flush=True)
    save(model, head)
    model.eval()
    torch.cuda.empty_cache()
    return dict(memory=memory, seed=seed, steps=steps, batch=batch, lr=lr, reveal_weight=reveal_weight, sigreg_weight=sigreg_weight, minutes=(time.time() - start) / 60,
                log=log, visible_error=visible_error(model, head, dev), scores=evaluate(model, {"reveal": ("reveal", head)}, dev))


def load(run):
    saved = torch.load(f"{run}.pt", map_location="cuda", weights_only=True)
    model, head = LeWM(CONTEXT[saved["args"]["memory"]]).cuda().eval(), reader().cuda()
    model.load_state_dict(saved["model"])
    head.load_state_dict(saved["head"])
    return model, head


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--memory", choices=CONTEXT, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--steps", type=int, default=16000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=5e-5, help="published value")
    p.add_argument("--reveal-weight", type=float, default=5.0)
    p.add_argument("--sigreg-weight", type=float, default=SIGREG_WEIGHT)
    p.add_argument("--out", default="runs/lewm")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = out / f"{a.memory}-{a.seed}"
    save = lambda model, head: torch.save(dict(model=model.state_dict(), head=head.state_dict(), args=vars(a)), f"{name}.pt")
    result = train(a.memory, a.seed, a.steps, a.batch, a.lr, a.reveal_weight, a.sigreg_weight, save)
    Path(f"{name}.json").write_text(json.dumps(result, indent=1))
    for r in result["scores"]:
        if r["regime"] == "observed":
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    print("visible-frame readout error (agent x, y, object x, y):", result["visible_error"])


if __name__ == "__main__":
    main()
