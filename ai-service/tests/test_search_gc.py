"""Full garbage collections wait until no move is being searched."""

import gc
import sys
import threading
import time

import pytest

from app.ai import move_capacity, search_gc
from app.ai.move_capacity import MoveCapacity
from app.ai.search_gc import NEVER, FullCollections


def wait_for(check):
    end = time.monotonic() + 10
    while not check() and time.monotonic() < end:
        time.sleep(0.005)
    assert check()


@pytest.fixture
def full(monkeypatch):
    """A fresh counter, the times of full collections, and the thresholds put back."""
    # The service's own counter may still hold Python back after an earlier test.
    real = search_gc.full_collections

    def idle():  # a worker of that test may still be finishing
        with real._lock:
            return not real._searches and not real._waiting

    wait_for(idle)
    if real._quiet is not None:
        real._quiet.cancel()
        real.hand_back()
    usual = gc.get_threshold()
    assert usual[2] != NEVER
    counter, times = FullCollections(), []

    def note(phase, info):
        if phase == "stop" and info["generation"] == 2:
            times.append(time.monotonic())

    monkeypatch.setattr(search_gc, "DELAY_SECONDS", 0.01)
    monkeypatch.setattr(move_capacity, "full_collections", counter)
    gc.callbacks.append(note)
    yield counter, times
    wait_for(lambda: not counter._waiting)  # its timers would change the next test's thresholds
    if counter._quiet is not None:
        counter._quiet.cancel()
    gc.callbacks.remove(note)
    gc.set_threshold(*usual)


def grow(keep, count=300_000):
    """Old objects, as a search tree leaves them; enough for Python to want a full collection."""
    keep.extend([i] for i in range(count))


def test_python_collects_in_the_middle_of_such_work_without_it(full):
    _, times = full
    keep = []
    gc.collect()
    times.clear()
    for _ in range(4):
        grow(keep)
    assert times


def test_none_during_a_search_and_one_after_it(full):
    counter, times = full
    capacity, keep = MoveCapacity(2), []
    gc.collect()
    times.clear()
    slot = capacity.reserve("game", 1)
    for _ in range(4):
        grow(keep)
    assert not times
    slot.close()
    wait_for(lambda: counter._quiet is not None)
    assert len(times) == 1


def test_python_does_not_start_one_when_the_next_request_arrives(full):
    counter, times = full
    keep = []
    counter.search_started()
    counter.search_finished()
    wait_for(lambda: counter._quiet is not None)
    times.clear()
    for _ in range(4):  # objects that come and go; Python counts each of them
        grow(keep)
        keep.clear()
    assert not times


def test_python_takes_over_after_a_quiet_spell(full, monkeypatch):
    counter, times = full
    monkeypatch.setattr(search_gc, "QUIET_SECONDS", 0.05)
    usual = gc.get_threshold()
    counter.search_started()
    assert gc.get_threshold() == (*usual[:2], NEVER)
    times.clear()
    counter.search_finished()
    wait_for(lambda: gc.get_threshold() == usual)
    assert times


def test_a_new_search_ends_the_quiet_spell(full, monkeypatch):
    counter, _ = full
    monkeypatch.setattr(search_gc, "QUIET_SECONDS", 0.1)
    usual = gc.get_threshold()
    counter.search_started()
    counter.search_finished()
    wait_for(lambda: counter._quiet is not None)
    counter.search_started()
    time.sleep(0.2)
    assert gc.get_threshold()[2] == NEVER
    counter.search_finished()
    wait_for(lambda: gc.get_threshold() == usual)


def test_waits_for_the_last_of_two_searches(full):
    counter, times = full
    counter._after_last = sys.getallocatedblocks()  # not doubled below
    capacity, keep = MoveCapacity(2), []
    first, second = capacity.reserve("one", 1), capacity.reserve_many([("two", 1), ("three", 1)])
    grow(keep, counter._after_last // 8)  # three blocks each
    times.clear()
    first.close()
    wait_for(lambda: not counter._waiting)
    assert not times
    second.close()
    wait_for(lambda: counter._quiet is not None)
    assert len(times) == 1


def test_a_worker_that_outlives_its_request_still_counts(full):
    counter, _ = full
    capacity, go = MoveCapacity(1), threading.Event()
    slot = capacity.reserve("game", 1)
    future = capacity.executor.submit(go.wait, 5)
    slot._workers += 1
    future.add_done_callback(slot._finished)
    slot.close()
    assert counter._searches == 1
    go.set()
    wait_for(lambda: counter._searches == 0)


def test_runs_during_searches_once_objects_have_doubled(full):
    counter, times = full
    keep = []
    counter._after_last = 1000
    counter.search_started()
    grow(keep)
    times.clear()
    counter.collect_if_due()
    assert len(times) == 1
    assert gc.get_threshold()[2] == NEVER


def test_no_collection_when_little_has_changed(full):
    counter, times = full
    gc.collect()
    counter._after_last = sys.getallocatedblocks()
    times.clear()
    counter.search_started()
    counter.search_finished()
    wait_for(lambda: counter._quiet is not None)
    assert not times


def test_a_check_does_not_break_a_tuple_another_search_is_building(full):
    counter, _ = full
    stop, built, errors = threading.Event(), [], []

    def search():
        while not stop.is_set():
            try:
                built.append(len(tuple([i] for i in range(3000))))
            except SystemError as error:
                errors.append(error)

    gc.set_threshold(100, 2, NEVER)  # unfinished tuples soon count as old
    usual = sys.getswitchinterval()
    sys.setswitchinterval(1e-5)
    thread = threading.Thread(target=search)
    thread.start()
    try:
        end = time.monotonic() + 2
        while time.monotonic() < end:
            counter._due()
    finally:
        stop.set()
        thread.join()
        sys.setswitchinterval(usual)
    assert built
    assert not errors


def test_a_finalizer_that_ends_a_search_does_not_block(full):
    counter, _ = full

    class Ends:
        def __del__(self):
            counter.search_finished()

    keep = []
    counter.search_started()
    grow(keep)  # so that a collection is due
    loop = Ends()
    loop.itself = loop
    del loop
    done = threading.Thread(target=counter.collect_if_due, daemon=True)
    done.start()
    done.join(10)
    assert not done.is_alive()
    wait_for(lambda: counter._searches == 0)
