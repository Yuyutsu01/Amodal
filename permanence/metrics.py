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
