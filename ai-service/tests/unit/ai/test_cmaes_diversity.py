"""Regression tests for app.ai.cmaes_diversity."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.ai.cmaes_diversity import (
    BehavioralVector,
    EliteArchive,
    EliteSolution,
    NoveltyArchive,
    compute_diversity_bonus,
    inject_elites_into_population,
)


def test_elite_archive_zero_capacity_does_not_crash():
    """EliteArchive(capacity_per_type=0).add() must not raise IndexError."""
    archive = EliteArchive(capacity_per_type=0)
    added = archive.add({"w": 1.0}, {"balanced": 0.9}, aggregate=0.9)
    assert added == []


def test_elite_archive_get_injection_candidates_keeps_distinct_tied_personas_and_guards_n():
    """Distinct personas with equal fitness must not be deduplicated away, and n<=0 returns []."""
    archive = EliteArchive(capacity_per_type=3)
    archive.add({"w": 1.0}, {"aggressive": 1.0}, aggregate=0.5)
    archive.add({"w": 9.0}, {"territorial": 1.0}, aggregate=0.5)

    cands = archive.get_injection_candidates(n=3)
    weights = [c.weights["w"] for c in cands]
    assert 1.0 in weights
    assert 9.0 in weights
    assert archive.get_injection_candidates(n=0) == []
    assert archive.get_injection_candidates(n=-1) == []


def test_novelty_archive_handles_zero_capacity_and_zero_k_nearest():
    """NoveltyArchive must not crash on capacity<=0 or produce NaN on k_nearest<=0."""
    zero_cap = NoveltyArchive(capacity=0, k_nearest=5)
    score = zero_cap.add(BehavioralVector(avg_game_length=50.0), {"w": 1.0})
    assert math.isfinite(score)
    assert zero_cap.behaviors == []

    zero_k = NoveltyArchive(capacity=5, k_nearest=0)
    zero_k.add(BehavioralVector(avg_game_length=50.0), {"w": 1.0})
    score2 = zero_k.add(BehavioralVector(avg_game_length=100.0), {"w": 2.0})
    assert math.isfinite(score2)


def test_inject_elites_handles_negative_or_excessive_injection_rate_and_empty_pop():
    """Negative injection_rate must not slice elites negatively; rate > 1 must clamp to pop size."""
    pop = np.zeros((4, 2), dtype=float)
    elites = [
        EliteSolution(weights={"a": 1.0, "b": 2.0}, fitness=1.0, per_opponent={}),
        EliteSolution(weights={"a": 3.0, "b": 4.0}, fitness=0.9, per_opponent={}),
    ]

    neg = inject_elites_into_population(pop, elites, ["a", "b"], injection_rate=-0.5)
    assert np.array_equal(neg, pop)

    empty = np.empty((0, 2), dtype=float)
    res_empty = inject_elites_into_population(empty, elites, ["a", "b"], injection_rate=0.5)
    assert res_empty.shape == (0, 2)

    over = inject_elites_into_population(pop, elites, ["a", "b"], injection_rate=5.0)
    assert over.shape == (4, 2)
    assert np.array_equal(over[-1], np.array([1.0, 2.0]))
    assert np.array_equal(over[-2], np.array([3.0, 4.0]))


def test_compute_diversity_bonus_handles_nan_and_non_positive_scale():
    """compute_diversity_bonus must return 0.0 on NaN inputs or non-positive scale."""
    pop_nan = np.array([[1.0, float("nan")], [2.0, 3.0]])
    bonus = compute_diversity_bonus(pop_nan, 0, scale=0.02)
    assert math.isfinite(bonus)
    assert bonus == 0.0

    pop = np.array([[0.0, 0.0], [10.0, 10.0]])
    assert compute_diversity_bonus(pop, 0, scale=-0.1) == 0.0
