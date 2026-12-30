"""Both prioritized replay APIs must sample populated leaves at their stored weights."""

import numpy as np
import pytest

from scripts.prioritized_replay import PrioritizedReplayBuffer, ReplayExperience
from scripts.td_error_prioritization import PrioritizedReplayBuffer as IndexBuffer


def experience(i: int) -> ReplayExperience:
    return ReplayExperience("synthetic", i, "hex8", 2)


def test_one_slot_tree_replaces_the_root_instead_of_propagating_to_itself():
    buffer = PrioritizedReplayBuffer(1, alpha=1)
    buffer.add(experience(1))
    buffer.update_priorities([0], [7.0])
    assert buffer.tree.total() == pytest.approx(7 + buffer.epsilon)
    buffer.add(experience(2))
    indices, records, weights = buffer.sample(3)
    assert indices == [0] * 3
    assert [row.move_idx for row in records] == [2] * 3
    np.testing.assert_array_equal(weights, np.ones(3))


def test_one_slot_index_buffer_never_counts_the_single_leaf_twice():
    buffer = IndexBuffer(1, alpha=1)
    assert buffer.add(3.0) == 0
    assert buffer.total_priority == pytest.approx(3 + buffer.epsilon)
    buffer.update(0, 1.0)
    assert buffer.total_priority == pytest.approx(1 + buffer.epsilon)


@pytest.mark.parametrize("edge", ["low", "high"])
def test_stratified_sampling_at_boundaries_cannot_select_an_unused_slot(monkeypatch, edge):
    # Capacity three puts unused slots 1 and 2 below the root's left child.
    monkeypatch.setattr(np.random, "uniform", lambda low, high: low if edge == "low" else high)
    objects = PrioritizedReplayBuffer(3)
    objects.add(experience(0))
    indices, records, weights = objects.sample(4)
    assert indices == [2] * 4
    assert [row.move_idx for row in records] == [0] * 4
    np.testing.assert_array_equal(weights, np.ones(4))

    numbers = IndexBuffer(3)
    numbers.add()
    slots, priorities, weights = numbers.sample(4)
    np.testing.assert_array_equal(slots, np.zeros(4))
    assert np.all(priorities > 0)
    np.testing.assert_array_equal(weights, np.ones(4))


def test_new_items_inherit_the_stored_maximum_once_even_after_reload(tmp_path):
    objects = PrioritizedReplayBuffer(3, alpha=0.5)
    objects.add(experience(0))
    objects.update_priorities([2], [-16.0])
    path = tmp_path / "synthetic.pkl"
    objects.save(path)
    loaded = PrioritizedReplayBuffer.load(path)
    loaded.add(experience(1))
    assert loaded.tree.tree[3] == loaded.tree.tree[2] == (16 + loaded.epsilon) ** 0.5

    numbers = IndexBuffer(3, alpha=0.5)
    numbers.add(9.0)
    numbers.add()
    assert numbers.tree[3] == numbers.tree[2] == (9 + numbers.epsilon) ** 0.5
    numbers.update(1, 16.0)
    numbers.add()
    assert numbers.tree[4] == numbers.tree[3] == (16 + numbers.epsilon) ** 0.5


def test_replacing_a_dominant_priority_keeps_small_siblings():
    buffer = IndexBuffer(2, alpha=1)
    buffer.add(1e24)
    buffer.add(1.0)
    buffer.update(0, 2.0)
    assert buffer.total_priority == pytest.approx(3.0 + 2 * buffer.epsilon)


@pytest.mark.parametrize(
    "indices,errors",
    [
        ([3, 4], [7, 3]),  # second leaf has no sample
        ([3, 3], [7, float("inf")]),
        ([3, 3], [7, np.bool_(True)]),
        ([3, 3], [7]),
        ([3], [7, 5]),
    ],
)
def test_bad_batch_cannot_partially_change_priorities(indices, errors):
    buffer = PrioritizedReplayBuffer(4)
    buffer.add(experience(1))
    before = buffer.tree.tree.copy()
    with pytest.raises(ValueError):
        buffer.update_priorities(indices, errors)
    np.testing.assert_array_equal(buffer.tree.tree, before)
    assert buffer.max_priority == 1


def test_index_buffer_rejects_empty_samples_and_updates_to_empty_slots():
    buffer = IndexBuffer(4)
    with pytest.raises(ValueError, match="empty"):
        buffer.sample(3)
    buffer.add()
    before = buffer.tree.copy()
    for slot in [-1, 1, 4, True]:
        with pytest.raises(ValueError):
            buffer.update(slot, 2)
    for bad in [np.nan, np.inf, True]:
        with pytest.raises(ValueError):
            buffer.add(bad)
    np.testing.assert_array_equal(buffer.tree, before)
    assert buffer.size == 1


@pytest.mark.parametrize("kind", [IndexBuffer, PrioritizedReplayBuffer])
def test_nonpositive_sizes_are_invalid(kind):
    for invalid in (True, 0, -1):
        with pytest.raises(ValueError, match="positive integer"):
            kind(invalid)
        with pytest.raises(ValueError, match="positive integer"):
            kind(2).sample(invalid)


def test_both_apis_sample_in_proportion_after_wraparound_and_repeated_updates(monkeypatch):
    monkeypatch.setattr(np.random, "uniform", lambda low, high: (low + high) / 2)
    objects = PrioritizedReplayBuffer(3, alpha=1, beta=0.5, epsilon=0.0, beta_increment=0)
    numbers = IndexBuffer(3, alpha=1, beta=0.5, epsilon=0.0, beta_increment=0)
    for i in range(4):
        objects.add(experience(i))
        assert numbers.add() == i % 3
    objects.update_priorities([2, 3, 4, 3], [2, 1, 3, 5])
    for slot, priority in enumerate([2, 5, 3]):
        numbers.update(np.int64(slot), priority)

    indices, records, weights = objects.sample(10)
    slots, priorities, batch_weights = numbers.sample(10)
    assert indices == [3] * 5 + [4] * 3 + [2] * 2
    assert [row.move_idx for row in records] == [1] * 5 + [2] * 3 + [3] * 2
    np.testing.assert_array_equal(slots, np.asarray(indices) - 2)
    np.testing.assert_array_equal(priorities, [5] * 5 + [3] * 3 + [2] * 2)
    np.testing.assert_allclose(weights, (2 / priorities) ** 0.5)
    np.testing.assert_allclose(batch_weights, weights)


def test_overflow_in_a_late_update_preserves_the_entire_tree():
    buffer = PrioritizedReplayBuffer(2, alpha=1)
    buffer.add(experience(0))
    buffer.add(experience(1))
    with pytest.raises(ValueError, match="overflow"):
        buffer.update_priorities([1, 2], [1e308, 1e308])
    np.testing.assert_array_equal(buffer.tree.tree, [2.0, 1.0, 1.0])
    assert buffer.max_priority == 1.0


def test_buffer_saved_with_incremental_rounding_still_samples(tmp_path):
    buffer = PrioritizedReplayBuffer(3, alpha=1, epsilon=0)
    buffer.add(experience(0))
    buffer.update_priorities([2], [0.1])
    # The old writer applied the change in the leaf's weight to its parent.
    buffer.tree.tree[0] = 1.0 + (0.1 - 1.0)
    assert buffer.tree.total() < buffer.tree.tree[2]
    path = tmp_path / "legacy.pkl"
    buffer.save(path)
    indices, rows, weights = PrioritizedReplayBuffer.load(path).sample(3)
    assert indices == [2] * 3
    assert [row.move_idx for row in rows] == [0] * 3
    np.testing.assert_array_equal(weights, np.ones(3))
