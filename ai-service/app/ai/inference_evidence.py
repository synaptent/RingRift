"""Request-local evidence of a search falling back despite loaded weights.

A search may catch a failed inference and still return a legal move. Report the
first failure to the owner of the search. Context variables propagate through
asyncio.to_thread without attaching request state to a reusable AI instance.
"""
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any


@dataclass
class SearchEvidence:
    failure: str | None = None
    # Why the move needed no search ("win", "random"), None if one ran.
    no_search: str | None = None
    nnue_forward_passes: int = 0
    cnn_forward_passes: int = 0
    cnn_positions: int = 0


_current: ContextVar[SearchEvidence | None] = ContextVar("search_evidence", default=None)
_EVIDENCE_LOCK = threading.Lock()


def current_search_evidence() -> SearchEvidence | None:
    """Return the active request's SearchEvidence, if any."""
    return _current.get()


def merge_search_evidence(
    target: SearchEvidence | None,
    source: SearchEvidence,
    *,
    cnn_positions: int | None = None,
) -> None:
    """Attribute worker-thread inference evidence back to the caller's request."""
    if target is None or target is source:
        return
    with _EVIDENCE_LOCK:
        if source.failure is not None and target.failure is None:
            target.failure = source.failure
        if source.cnn_forward_passes > 0:
            target.cnn_forward_passes += source.cnn_forward_passes
            target.cnn_positions += source.cnn_positions if cnn_positions is None else cnn_positions
        if source.nnue_forward_passes > 0:
            target.nnue_forward_passes += source.nnue_forward_passes


@contextmanager
def observe_search() -> Iterator[SearchEvidence]:
    evidence = SearchEvidence()
    token = _current.set(evidence)
    try:
        yield evidence
    finally:
        _current.reset(token)


def record_fallback(reason: str = "neural_inference_failed") -> None:
    evidence = _current.get()
    if evidence is not None:
        with _EVIDENCE_LOCK:
            if evidence.failure is None:
                evidence.failure = reason


def record_no_search(why: str) -> None:
    """The move was chosen before any search, so no network was asked."""
    evidence = _current.get()
    if evidence is not None:
        with _EVIDENCE_LOCK:
            evidence.no_search = why


def record_nnue_forward() -> None:
    evidence = _current.get()
    if evidence is not None:
        with _EVIDENCE_LOCK:
            evidence.nnue_forward_passes += 1


def record_cnn_forward(positions: int) -> None:
    """Count completed batches, excluding cache hits and model warm-ups."""
    evidence = _current.get()
    if evidence is not None:
        with _EVIDENCE_LOCK:
            evidence.cnn_forward_passes += 1
            evidence.cnn_positions += positions


def checked_values(values: Any, count: int) -> list[float]:
    """Exactly one finite scalar per state, before caching or conversion."""
    try:
        if isinstance(values, (str, bytes)) or len(values) != count:
            raise ValueError("incomplete neural values")
        result = [float(x) for x in values]
    except (TypeError, OverflowError) as exc:
        raise ValueError("invalid neural value") from exc
    if len(result) != count or not all(map(math.isfinite, result)):
        raise ValueError("invalid neural values")
    return result
