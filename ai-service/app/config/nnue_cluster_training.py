"""Block on training the small (NNUE) networks through the cluster.

The cluster job saved each small network as ``models/canonical_<board>_<players>p.pth``,
which is the file name of the big network for that board. A successful run would
have replaced the big network on that machine.

The endpoint that ran the job now always refuses, whatever the flag below says.
Before the job returns, it must save under new file names, and a person must
approve each new network before it is used. The flag only keeps the callers from
asking for a job that can't start.
"""

from __future__ import annotations

import logging

NNUE_CLUSTER_TRAINING_BLOCKED = True

NNUE_CLUSTER_TRAINING_MESSAGE = (
    "Cluster training of the small (NNUE) networks is blocked: "
    "it would save over the big network's file. "
    "See app/config/nnue_cluster_training.py."
)

_reported_callers: set[str] = set()


def nnue_training_refusal() -> dict[str, object]:
    """The JSON answer to a request for this training."""
    return {"success": False, "blocked": True, "error": NNUE_CLUSTER_TRAINING_MESSAGE}


def report_nnue_training_blocked(logger: logging.Logger, caller: str) -> None:
    """Log the block once per caller, so that periodic checks don't repeat it."""
    if caller not in _reported_callers:
        _reported_callers.add(caller)
        logger.warning("%s: %s", caller, NNUE_CLUSTER_TRAINING_MESSAGE)
