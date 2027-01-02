"""Plan with trained LeWorldModel designs, on the same episodes as the main runs.

    py -3.11 lewm_eval.py long-1000 short-1000 --out results/lewm_trial_planning.json

Uses the frozen planner and scorer. Only the imagining is faster: every candidate plan shares one
history, so that is processed once. Task B stops at k = 16 and Task A too, because longer episodes
plus the planning steps would overflow the window the model was trained with.
"""
import argparse
import json
import time
from pathlib import Path
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

import planning_eval
from lewm import DIM, SLOT
from permanence import model_planner
from permanence.model_planner import Belief

DRAWER_KS, CORRIDOR_KS = (1, 4, 8, 16), (8, 12, 16)
PLANS_AT_ONCE = 4096  # fits beside the model in 6 GB


class FastBelief(Belief):
    @torch.no_grad()
    def imagine(self, plans):
        n, samples, horizon, _ = plans.shape
        w = self.h.view(n, self.model.context, SLOT)
        used = int(w[0, :, -1].sum())
        with torch.autocast(self.device, torch.bfloat16, enabled=self.device == "cuda"):  # as in training
            if used + horizon > self.model.context:  # the window slides, so nothing can be reused
                return super().imagine(plans)
            lid = torch.cat([w[:, 1:used, DIM], self.z[:, DIM:]], 1)
            history = self._remember(w[:, :used, :DIM], torch.cat([w[:, :used, DIM + 1:DIM + 3], lid[..., None]], -1))
            a = torch.as_tensor(plans, dtype=torch.float32, device=self.device)
            size = max(1, PLANS_AT_ONCE // n)
            return torch.cat([self._continue(history, used, c) for c in a.split(size, 1)], 1).cpu()

    def _blocks(self):
        return self.model.jepa.predictor.transformer.layers

    def _project(self, block, x, c):
        """Queries, keys and values (batch, heads, steps, size), and the gates for the rest of the block."""
        shift, scale, gate, *rest = block.adaLN_modulation(c).chunk(6, -1)
        y = block.attn.norm(block.norm1(x) * (1 + scale) + shift)
        q, k, v = (t.unflatten(-1, (block.attn.heads, -1)).transpose(1, 2) for t in block.attn.to_qkv(y).chunk(3, -1))
        return q, k, v, gate, rest

    def _finish(self, block, x, attended, gate, rest):
        shift, scale, gate2 = rest
        x = x + gate * block.attn.to_out(attended.transpose(1, 2).flatten(2))
        return x + gate2 * block.mlp(block.norm2(x) * (1 + scale) + shift)

    def _remember(self, emb, condition):
        """Keys and values of the shared history, for every block."""
        x, c, out = emb + self.model.jepa.predictor.pos_embedding[:, :emb.shape[1]], self.model.jepa.action_encoder(condition), []
        for block in self._blocks():
            q, k, v, gate, rest = self._project(block, x, c)
            out.append((k, v))
            x = self._finish(block, x, F.scaled_dot_product_attention(q, k, v, is_causal=True), gate, rest)
        return out

    def _next(self, history, own, position, emb, action, is_open, keep):
        """One step for every plan: each attends to its episode's history and to its own steps."""
        n, jepa = len(history[0][0]), self.model.jepa
        c = jepa.action_encoder(torch.cat([action, torch.full_like(action[:, :1], is_open)], -1)[:, None])
        x = emb[:, None] + jepa.predictor.pos_embedding[:, position:position + 1]
        for i, (block, (K, V)) in enumerate(zip(self._blocks(), history)):
            q, k, v, gate, rest = self._project(block, x, c)
            if own[i] is not None:
                k, v = torch.cat([own[i][0], k], 2), torch.cat([own[i][1], v], 2)
            if keep:
                own[i] = (k, v)
            shared = q.unflatten(0, (n, -1)).squeeze(3).transpose(1, 2)  # (n, heads, plans, size)
            past = (shared @ K.transpose(-1, -2)).transpose(1, 2).flatten(0, 1)[:, :, None]
            weight = (torch.cat([past, q @ k.transpose(-1, -2)], -1).float() / q.shape[-1] ** 0.5).softmax(-1).to(v.dtype)
            seen = K.shape[2]
            from_past = weight[..., :seen].squeeze(2).unflatten(0, (n, -1)).transpose(1, 2) @ V
            x = self._finish(block, x, from_past.transpose(1, 2).flatten(0, 1)[:, :, None] + weight[..., seen:] @ v, gate, rest)
        return jepa.pred_proj(jepa.predictor.transformer.norm(x)[:, 0]).float()

    def _continue(self, history, used, actions):
        n, samples, horizon, _ = actions.shape
        a, emb = actions.flatten(0, 1), self.z[:, :DIM].repeat_interleave(samples, 0)
        own = [None] * len(history)
        for t in range(horizon):
            last = t + 1 == horizon
            emb = self._next(history, own, used + t, emb, a[:, t], float(last), keep=not last)
        return self.head(torch.cat([emb, torch.ones_like(emb[:, :1])], -1)).float().view(n, samples, 4)


def plan(model, head, task, rng, device):
    """The frozen plan_with_model, imagining faster."""
    with mock.patch.object(model_planner, "Belief", FastBelief):
        return model_planner.plan_with_model(model, head, task, rng, device)


def score(run, n):
    """The frozen planning_eval.score, for a LeWorldModel run."""
    from train_lewm import load
    model, head = load(run)
    with mock.patch.multiple(planning_eval, load=lambda _: (model, {"reveal": head}, None), plan_with_model=plan,
                             DRAWER_KS=DRAWER_KS, CORRIDOR_KS=CORRIDOR_KS):
        return planning_eval.score(run, n)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+", help="names such as long-1000")
    p.add_argument("--runs", default="runs/lewm")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.9)  # fail rather than spill into system memory
    results, start = [], time.time()
    for name in a.models:
        r = score(f"{a.runs}/{name}", a.episodes)
        results.append(r)
        print(f"{name}  A " + "  ".join(f"k={d['k']}: {d['success']}" for d in r["drawer"]))
        for c in r["corridor"]:
            print(f"  B k={c['k']:<3}", {x: v for x, v in c.items() if x != "k"})
        print("  H3", r["h3"], f"{time.time() - start:.0f} s", flush=True)
    Path(a.out).write_text(json.dumps(dict(episodes=a.episodes, models=results), indent=1))


if __name__ == "__main__":
    main()
