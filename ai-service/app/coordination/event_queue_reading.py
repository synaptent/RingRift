"""How the event router reads the queue between programs.

QueueReadingMixin is part of UnifiedEventRouter. It decides which events from the queue
are handed out, and when. send_only() is for short programs, listen_as() for runs of
self-play and training. hold_waiting_events(), release_waiting_events() and
stop_holding_waiting_events() are for the start of a long-running program.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

from app.coordination.event_normalization import normalize_event_type

if TYPE_CHECKING:
    from app.coordination.cross_process_events import CrossProcessEvent, CrossProcessEventPoller
    from app.coordination.event_router import RouterEvent

logger = logging.getLogger(__name__)


# What a run of self-play or training may receive from other programs under its own name:
# only what steers the run itself. Events that start work somewhere (training, promotion,
# rollback, export, copying, more games) stay with the programs that share the usual name.
# LOW_QUALITY_DATA_WARNING and QUALITY_SCORE_UPDATED do too: the pause that the first one
# starts has no end of its own, so one bad database could stop all self-play of a board.
SELFPLAY_EVENTS = (
    "QUALITY_PENALTY_APPLIED",
    "CURRICULUM_ADVANCED",
    "HYPERPARAMETER_UPDATED",
    "ADAPTIVE_PARAMS_CHANGED",
    "SELFPLAY_RATE_CHANGED",
    "EXPLORATION_BOOST",
)
TRAINING_EVENTS = (
    "HYPERPARAMETER_UPDATED",
    "ADAPTIVE_PARAMS_CHANGED",
)


class QueueReadingMixin:
    """The part of UnifiedEventRouter that deals with the queue between programs."""

    program_only_sends = False  # See send_only()
    program_name: tuple[str, tuple[str, ...]] | None = None  # See listen_as()
    _sync_lock: threading.Lock
    _enable_cp_polling: bool
    _poll_interval: float
    _on_cross_process_event: Callable[[CrossProcessEvent], None]
    _global_subscribers: list[Callable[..., Any]]
    _subscribers: dict[str, list[Callable[..., Any]]]
    _dedup_ttl_seconds: float
    _hash_counts: Counter[str]
    _seen_content_hashes: set[str]

    def _init_queue_reading(self) -> None:
        self._cp_poller: CrossProcessEventPoller | None = None
        self._receivers_ready = False
        self._reads_queue = False
        self._own_event_types: frozenset[str] | None = None  # None = all types
        # Events in the queue that this program's receivers got at once when it sent them
        self._delivered_in_queue: set[int] = set()
        self._delivered_in_queue_lock = threading.Lock()
        # When the latest events with a certain content were sent
        self._hash_sent_at: dict[str, deque[float]] = {}

    @staticmethod
    def forget_program() -> None:
        """Undo send_only() and listen_as() of the program (for testing)."""
        QueueReadingMixin.program_only_sends = False
        QueueReadingMixin.program_name = None

    def _may_take(self, event: CrossProcessEvent) -> bool:
        """Whether an event from the queue may be handed out and acked now.

        The poller starts before the program has registered its receivers. Until
        receivers_ready(), an event without a receiver stays in the queue.
        """
        event_type = normalize_event_type(event.event_type)
        if self._own_event_types is not None and event_type.upper() not in self._own_event_types:
            self._already_delivered(event.event_id)  # It won't come again, so forget it
            return False
        return self._receivers_ready or self._has_receiver(event_type)

    def _has_receiver(self, event_type: str) -> bool:
        return bool(self._global_subscribers) or bool(self._subscribers.get(event_type))

    def _note_delivered(self, queue_event_id: int) -> None:
        """Remember an event in the queue that the receivers here have got already.

        The poller may read it much later, when dedup has forgotten it. It isn't acked
        here, because another program can read the queue under the same name.
        """
        if self._cp_poller and queue_event_id > 0:
            with self._delivered_in_queue_lock:
                self._delivered_in_queue.add(queue_event_id)

    def _already_delivered(self, queue_event_id: int) -> bool:
        with self._delivered_in_queue_lock:
            if queue_event_id not in self._delivered_in_queue:
                return False
            # The poller goes through the queue in order, so it is past all earlier ones
            self._delivered_in_queue = {i for i in self._delivered_in_queue if i > queue_event_id}
            return True

    def _start_reading(self) -> None:
        """Read the queue between programs, from the first receiver on."""
        poller = self._cp_poller
        if not poller:
            return
        if not self._receivers_ready:
            poller.look_again()  # Events may be waiting for this receiver
        with self._sync_lock:
            if self._reads_queue:
                return
            self._reads_queue = True
        try:
            poller.start()
        except (OSError, RuntimeError, sqlite3.Error) as e:
            poller.stop()
            self._reads_queue = False  # The next receiver tries again
            logger.error(f"[EventRouter] Cannot read the queue between programs: {e}")

    def send_only(self) -> None:
        """Never read the queue between programs, whatever receivers register.

        For short programs that would take events away from a long-running one.
        """
        poller, self._cp_poller = self._cp_poller, None
        if poller:
            poller.stop()

    def listen_as(self, name: str, event_types: Iterable[str]) -> None:
        """Read the queue under a name of this run's own, and only these event types.

        The run gets the events sent after its first receiver is registered. It takes none
        away from the programs that share the usual name, and none of theirs is delivered to it.
        """
        self.send_only()
        self._own_event_types = frozenset(normalize_event_type(t).upper() for t in event_types)
        if not self._enable_cp_polling:
            return
        from app.coordination.cross_process_events import CrossProcessEventPoller

        self._cp_poller = CrossProcessEventPoller(
            process_name=name,
            poll_interval=self._poll_interval,
            may_handle=self._may_take,
            one_run=True,
        )
        self._cp_poller.register_handler(None, self._on_cross_process_event)
        if self._reads_queue:  # Receivers are registered already
            self._reads_queue = False
            self._start_reading()

    @staticmethod
    def _sent_at(event: RouterEvent) -> float:
        """When an event was sent. Only events from the queue can be older than now."""
        return event.cross_process_event.created_at if event.cross_process_event else time.time()

    def _remember_sent_at(self, event: RouterEvent) -> None:
        self._hash_sent_at.setdefault(event.content_hash, deque(maxlen=20)).append(self._sent_at(event))

    def _forget_one(self, content_hash: str) -> None:
        """Forget one event with this content, and the content itself after the last one."""
        self._hash_counts[content_hash] -= 1
        if self._hash_counts[content_hash] <= 0:
            self._seen_content_hashes.discard(content_hash)
            del self._hash_counts[content_hash]
            self._hash_sent_at.pop(content_hash, None)

    def _sent_together(self, event: RouterEvent) -> bool:
        """Whether an event with the same content was sent at about the same time.

        Then it is the same event, which came by another way. When it was read says nothing:
        after a restart, events that were sent hours apart are read within seconds.
        """
        sent_at = self._sent_at(event)
        others = list(self._hash_sent_at.get(event.content_hash, ()))
        return any(abs(sent_at - other) <= self._dedup_ttl_seconds for other in others)

    def hold_events(self) -> None:
        """Hold all events from the queue until receivers_ready().

        For the very start of a program that is sure to call receivers_ready() at the
        end of its start. All its receivers then get the waiting events in order. If the
        start fails, receivers_ready() must not be called: the events stay in the queue.
        If the program goes on without some of its receivers, call stop_holding_events().
        """
        if self._cp_poller and not self._receivers_ready:
            self._cp_poller.hold()

    def stop_holding_events(self) -> None:
        """Hand out the held events that have a receiver, although some receivers are missing.

        The other events stay in the queue, unacked.
        """
        if self._cp_poller:
            self._cp_poller.resume()

    def receivers_ready(self) -> None:
        """Say that this program has registered all its receivers.

        From now on, events from the queue that have no receiver here are acked too.
        A program that doesn't call this leaves them unacked until they expire.
        """
        self._receivers_ready = True
        if self._cp_poller:
            self._cp_poller.resume()


def send_only() -> None:
    """Say at the start of a short program that it sends events but reads none.

    Some modules register receivers that only make sense in a long-running program.
    In a short one they would take events away from the master loop.
    """
    import app.coordination.event_router as event_router

    with event_router._router_lock:
        QueueReadingMixin.program_only_sends = True
        router = event_router._router
    if router is not None:
        router.send_only()


def listen_as(name: str, event_types: Iterable[str]) -> None:
    """Say at the start of a run that it reads the queue under its own name.

    See QueueReadingMixin.listen_as() and the lists SELFPLAY_EVENTS and TRAINING_EVENTS.
    """
    import app.coordination.event_router as event_router

    with event_router._router_lock:
        QueueReadingMixin.program_name = (name, tuple(event_types))
        router = event_router._router
    if router is not None:
        router.listen_as(*QueueReadingMixin.program_name)


def hold_waiting_events(program: str) -> None:
    """Hold the events that wait in the queue until release_waiting_events().

    Not being able to do so must not end the start of the program.
    """
    try:
        from app.coordination.event_router import get_router

        get_router().hold_events()
    except (ImportError, RuntimeError, sqlite3.Error) as e:
        logger.warning(f"[{program}] Could not hold the events that wait in the queue: {e}")


def stop_holding_waiting_events(program: str) -> None:
    """Hand out the waiting events that have a receiver: the program goes on without the others."""
    try:
        from app.coordination.event_router import get_router

        get_router().stop_holding_events()
    except (ImportError, RuntimeError, sqlite3.Error) as e:
        logger.warning(f"[{program}] Could not hand out the events that wait in the queue: {e}")


def release_waiting_events(program: str) -> None:
    """Hand out the waiting events: all receivers of the program are ready now."""
    try:
        from app.coordination.event_router import get_router

        get_router().receivers_ready()
    except (ImportError, RuntimeError, sqlite3.Error) as e:
        logger.warning(f"[{program}] Could not tell the event router that all receivers are ready: {e}")
