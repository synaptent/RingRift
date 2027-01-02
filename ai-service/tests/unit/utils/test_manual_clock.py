"""Tests for the manual_clock fixture."""

import time


def test_stands_still_until_moved(manual_clock):
    start = time.time()
    assert time.time() == start

    manual_clock.advance(3600)

    assert time.time() == start + 3600


def test_time_kept_by_a_module_is_real_again_after_the_test(manual_clock):
    """A dataclass first imported in a test keeps time.time for default_factory."""
    kept = time.time
    manual_clock.advance(3600)
    assert kept() == manual_clock.now

    manual_clock.stop()

    assert kept() < manual_clock.now
