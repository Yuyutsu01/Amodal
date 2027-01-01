"""The reveal is the only frame that rewards memory, so it must have its own loss term."""
import torch

from train import prediction_errors, prediction_loss


def test_reveal_error_is_not_diluted_by_easy_peek_frames():
    z = torch.zeros(4, 10, 8)
    pred = torch.zeros(4, 9, 8)
    pred[:, -1] = 1  # wrong only about the reveal
    closed = torch.zeros(4, 10, dtype=torch.bool)
    closed[:, 6:9] = True
    e = prediction_errors(pred, z, closed)
    assert e["reveal"] == 1 and e["peek"] == 0 and e["closed"] == 0


def test_missing_frame_kinds_give_zero_not_nan():
    closed = torch.tensor([[True] * 6 + [False]])
    e = prediction_errors(torch.ones(1, 6, 8), torch.zeros(1, 7, 8), closed)
    assert e["peek"] == 0 and e["closed"] == 1 and e["reveal"] == 1


def test_extra_reveal_weight_does_not_pull_on_the_target_embedding():
    closed = torch.zeros(4, 10, dtype=torch.bool)
    closed[:, 6:9] = True
    grads = []
    for weight in (1, 5):
        z = torch.randn(4, 10, 8, generator=torch.Generator().manual_seed(0), requires_grad=True)
        pred = torch.zeros(4, 9, 8, requires_grad=True)
        prediction_loss(pred, z, closed, weight).backward()
        grads.append((z.grad, pred.grad[:, -1]))
    assert torch.allclose(grads[0][0], grads[1][0])
    assert torch.allclose(5 * grads[0][1], grads[1][1])
