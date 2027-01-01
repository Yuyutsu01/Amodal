"""Scores computed from decoded positions must rank known beliefs correctly."""
import numpy as np
import pytest

from permanence.probes import corridor_scores, corridor_truth, drawer_accuracy


def test_drawer_accuracy_reads_the_cell_from_height():
    cell = np.array([1, 0, 1, 0])
    assert drawer_accuracy(np.array([0.7, 0.3, 0.6, 0.2]), cell) == 1
    assert drawer_accuracy(np.array([0.3, 0.7, 0.6, 0.2]), cell) == 0.5


@pytest.fixture(scope="module")
def truth():
    return corridor_truth(n=1000, k=8, seed=0)


def test_corridor_scores_for_known_beliefs(truth):
    true = corridor_scores(truth.xo, truth)
    snap = corridor_scores(truth.xo_start, truth)
    body = corridor_scores(truth.furthest + 0.095, truth)
    assert true["gain"] == pytest.approx(1) and true["error_moved"] == pytest.approx(0)
    assert snap["gain"] == pytest.approx(0, abs=1e-6) and snap["error_moved"] > 0.05
    assert body["error_moved"] == pytest.approx(0) and body["error_not_moved"] > 0.05
