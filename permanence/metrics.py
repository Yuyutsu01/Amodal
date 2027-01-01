"""Task B scores."""
import numpy as np


def position_gains(decoded, object_start, agent_start, object_travel, agent_travel):
    """What the decoded object position depends on, as one linear fit.

    seen: 1 if the last seen position is remembered.
    gain: 1 if the object's hidden travel is tracked, 0 for a snapshot.
    body: 1 if the agent's own hidden travel is mistaken for the object's.
    body_start: dependence on where the agent started; above 0 also points to body tracking.

    Both start positions must be in the fit. Without them a model that always guesses the same
    spot scores a gain of 1, because travel is correlated with where the object started.
    """
    x = np.stack([object_start, agent_start, object_travel, agent_travel, np.ones_like(object_start)], 1)
    b = np.linalg.lstsq(x, decoded, rcond=None)[0]
    return dict(seen=float(b[0]), body_start=float(b[1]), gain=float(b[2]), body=float(b[3]))


def failure_slope(failed, error, k, ridge=1e-6):
    """Rise in the log-odds of failure per 0.01 of decoded position error, within k.

    Logistic regression with one intercept per k. NaN if every episode ended the same way.
    """
    failed, k = np.asarray(failed, float), np.asarray(k)
    if failed.min() == failed.max():
        return float("nan")
    x = np.column_stack([np.asarray(error) / 0.01] + [(k == v).astype(float) for v in np.unique(k)])
    w = np.zeros(x.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        gradient = x.T @ (failed - p) - ridge * w
        curvature = (x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(w))
        step = np.linalg.solve(curvature, gradient)
        w += np.clip(step, -5, 5)
        if np.abs(step).max() < 1e-8:
            break
    return float(w[0])
