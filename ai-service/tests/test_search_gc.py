"""Full garbage collections wait until no move is being searched."""

import gc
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
    usual = gc.get_threshold()
    counter, times = FullCollections(), []

    def note(phase, info):
        if phase == "stop" and info["generation"] == 2:
            times.append(time.monotonic())

    monkeypatch.setattr(search_gc, "DELAY_SECONDS", 0.01)
    monkeypatch.setattr(move_capacity, "full_collections", counter)
    gc.callbacks.append(note)
    yield counter, times
    wait_for(lambda: not counter._waiting)  # its timer would change the next test's thresholds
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
    _, times = full
    usual = gc.get_threshold()
    capacity, keep = MoveCapacity(2), []
    gc.collect()
    times.clear()
    slot = capacity.reserve("game", 1)
    for _ in range(4):
        grow(keep)
    assert not times
    slot.close()
    wait_for(lambda: gc.get_threshold() == usual)
    assert len(times) == 1


def test_waits_for_the_last_of_two_searches(full):
    counter, times = full
    counter._after_last = len(gc.get_objects())  # not doubled below
    usual = gc.get_threshold()
    capacity, keep = MoveCapacity(2), []
    first, second = capacity.reserve("one", 1), capacity.reserve_many([("two", 1), ("three", 1)])
    grow(keep, counter._after_last // 2)
    times.clear()
    first.close()
    wait_for(lambda: not counter._waiting)
    assert not times and gc.get_threshold()[2] == NEVER
    second.close()
    wait_for(lambda: gc.get_threshold() == usual)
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


def test_a_search_that_starts_before_the_timer_keeps_the_usual_thresholds(full):
    counter, _ = full
    usual = gc.get_threshold()
    for _ in range(3):
        counter.search_started()
        counter.search_finished()
    wait_for(lambda: gc.get_threshold() == usual)
    counter.collect_if_due()
    assert gc.get_threshold() == usual


def test_no_collection_when_little_has_changed(full):
    counter, times = full
    gc.collect()
    counter._after_last = len(gc.get_objects(2))
    times.clear()
    counter.search_started()
    counter.search_finished()
    wait_for(lambda: not counter._waiting)
    assert not times


def test_old_objects_are_not_listed_when_few_can_be_new(full, monkeypatch):
    counter, _ = full
    gc.collect()
    counter._after_last = 1_000_000
    monkeypatch.setattr(search_gc.gc, "get_objects", lambda *_: pytest.fail("listed"))
    counter.collect_if_due()


def test_a_finalizer_that_ends_a_search_does_not_block(full):
    counter, _ = full

    class Ends:
        def __del__(self):
            counter.search_finished()

    counter.search_started()
    loop = Ends()
    loop.itself = loop
    del loop
    done = threading.Thread(target=counter.collect_if_due, daemon=True)
    done.start()
    done.join(10)
    assert not done.is_alive()
    wait_for(lambda: not counter._waiting)
