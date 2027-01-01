"""Tests for app/ai/cache_invalidation.py.

Tests the unified cache invalidation system for model promotion.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from dataclasses import fields


# Test module imports
def test_module_imports():
    """Verify the module can be imported without errors."""
    from app.ai import cache_invalidation
    assert cache_invalidation is not None


class TestCacheInvalidationResult:
    """Tests for CacheInvalidationResult dataclass."""

    def test_dataclass_creation(self):
        from app.ai.cache_invalidation import CacheInvalidationResult
        result = CacheInvalidationResult(
            cache_name="test_cache",
            success=True,
        )
        assert result.cache_name == "test_cache"
        assert result.success is True

    def test_default_values(self):
        from app.ai.cache_invalidation import CacheInvalidationResult
        result = CacheInvalidationResult(
            cache_name="test",
            success=True,
        )
        assert result.items_cleared == 0
        assert result.error is None
        assert result.duration_ms == 0.0

    def test_items_cleared_field(self):
        from app.ai.cache_invalidation import CacheInvalidationResult
        result = CacheInvalidationResult(
            cache_name="test",
            success=True,
            items_cleared=100,
        )
        assert result.items_cleared == 100

    def test_error_field(self):
        from app.ai.cache_invalidation import CacheInvalidationResult
        result = CacheInvalidationResult(
            cache_name="test",
            success=False,
            error="Cache clear failed",
        )
        assert result.error == "Cache clear failed"

    def test_duration_field(self):
        from app.ai.cache_invalidation import CacheInvalidationResult
        result = CacheInvalidationResult(
            cache_name="test",
            success=True,
            duration_ms=50.5,
        )
        assert result.duration_ms == 50.5

    def test_has_required_fields(self):
        from app.ai.cache_invalidation import CacheInvalidationResult
        field_names = [f.name for f in fields(CacheInvalidationResult)]
        assert "cache_name" in field_names
        assert "success" in field_names


class TestFullInvalidationResult:
    """Tests for FullInvalidationResult dataclass."""

    def test_dataclass_creation(self):
        from app.ai.cache_invalidation import FullInvalidationResult
        result = FullInvalidationResult()
        assert result.total_success is True
        assert result.caches_cleared == 0

    def test_default_values(self):
        from app.ai.cache_invalidation import FullInvalidationResult
        result = FullInvalidationResult()
        assert result.total_success is True
        assert result.caches_cleared == 0
        assert result.total_items_cleared == 0
        assert result.results == []
        assert result.trigger_reason == ""
        assert result.model_id == ""

    def test_results_list(self):
        from app.ai.cache_invalidation import FullInvalidationResult, CacheInvalidationResult
        cache_result = CacheInvalidationResult(cache_name="test", success=True)
        full_result = FullInvalidationResult(
            results=[cache_result],
            caches_cleared=1,
        )
        assert len(full_result.results) == 1
        assert full_result.caches_cleared == 1

    def test_with_model_id(self):
        from app.ai.cache_invalidation import FullInvalidationResult
        result = FullInvalidationResult(
            model_id="model-123",
            trigger_reason="promotion",
        )
        assert result.model_id == "model-123"
        assert result.trigger_reason == "promotion"


class TestModelPromotionCacheInvalidator:
    """Tests for ModelPromotionCacheInvalidator class."""

    def test_class_exists(self):
        from app.ai.cache_invalidation import ModelPromotionCacheInvalidator
        assert ModelPromotionCacheInvalidator is not None

    def test_initialization(self):
        from app.ai.cache_invalidation import ModelPromotionCacheInvalidator
        invalidator = ModelPromotionCacheInvalidator()
        assert invalidator is not None

    def test_initialization_with_cooldown(self):
        from app.ai.cache_invalidation import ModelPromotionCacheInvalidator
        invalidator = ModelPromotionCacheInvalidator(
            invalidation_cooldown_seconds=10.0,
        )
        assert invalidator.invalidation_cooldown_seconds == 10.0

    def test_initialization_with_gpu_clear(self):
        from app.ai.cache_invalidation import ModelPromotionCacheInvalidator
        invalidator = ModelPromotionCacheInvalidator(
            clear_gpu_memory=False,
        )
        assert invalidator.clear_gpu_memory is False


class TestInvalidateAllCaches:
    """Tests for invalidate_all_caches function."""

    def test_function_exists(self):
        from app.ai.cache_invalidation import invalidate_all_caches
        assert callable(invalidate_all_caches)

    def test_returns_full_invalidation_result(self):
        from app.ai.cache_invalidation import invalidate_all_caches, FullInvalidationResult
        # Should work even if no caches are registered
        result = invalidate_all_caches()
        assert isinstance(result, FullInvalidationResult)


class TestWirePromotionToCacheInvalidation:
    """Tests for wire_promotion_to_cache_invalidation function."""

    def test_function_exists(self):
        from app.ai.cache_invalidation import wire_promotion_to_cache_invalidation
        assert callable(wire_promotion_to_cache_invalidation)

    def test_returns_invalidator_or_none(self):
        import app.ai.cache_invalidation as ci
        from app.ai.cache_invalidation import (
            ModelPromotionCacheInvalidator,
            wire_promotion_to_cache_invalidation,
        )

        prev_invalidator = ci._cache_invalidator
        ci._cache_invalidator = None
        try:
            with patch.object(
                ModelPromotionCacheInvalidator,
                "subscribe_to_promotion_events",
                return_value=True,
            ) as mock_sub:
                result = wire_promotion_to_cache_invalidation(
                    invalidation_cooldown_seconds=2.5,
                    clear_gpu_memory=False,
                )
            assert isinstance(result, ModelPromotionCacheInvalidator)
            assert result.invalidation_cooldown_seconds == 2.5
            assert result.clear_gpu_memory is False
            mock_sub.assert_called_once()
        finally:
            ci._cache_invalidator = prev_invalidator


class TestModuleExports:
    """Test module exports and __all__."""

    def test_has_main_exports(self):
        import app.ai.cache_invalidation as module
        expected_exports = [
            "CacheInvalidationResult",
            "FullInvalidationResult",
            "ModelPromotionCacheInvalidator",
            "invalidate_all_caches",
        ]
        for name in expected_exports:
            assert hasattr(module, name), f"Missing export: {name}"


class TestEdgeCases:
    """Test edge cases and error handling."""

    def test_invalidation_result_with_zero_items(self):
        from app.ai.cache_invalidation import CacheInvalidationResult
        result = CacheInvalidationResult(
            cache_name="empty_cache",
            success=True,
            items_cleared=0,
        )
        assert result.success is True
        assert result.items_cleared == 0

    def test_full_invalidation_with_partial_failure(self):
        from app.ai.cache_invalidation import FullInvalidationResult, CacheInvalidationResult
        results = [
            CacheInvalidationResult(cache_name="cache1", success=True),
            CacheInvalidationResult(cache_name="cache2", success=False, error="Failed"),
        ]
        full_result = FullInvalidationResult(
            total_success=False,
            caches_cleared=1,
            results=results,
        )
        assert full_result.total_success is False
        assert full_result.caches_cleared == 1
        assert len(full_result.results) == 2


class TestCacheInvalidatorSubscriptionLifecycle:
    """Regression tests for subscription leaks, idempotency, re-wiring, and None payload."""

    def test_unsubscribe_removes_all_triggers_not_just_model_promoted(self):
        from app.ai.cache_invalidation import ModelPromotionCacheInvalidator

        active: list[tuple[object, object]] = []

        class FakeBus:
            def subscribe(self, etype, handler):
                active.append((etype, handler))

            def unsubscribe(self, etype, handler):
                active.remove((etype, handler))

        bus = FakeBus()
        inv = ModelPromotionCacheInvalidator(clear_gpu_memory=False)
        with patch("app.coordination.event_router.get_event_bus", return_value=bus):
            count = inv.subscribe_to_all_invalidation_triggers()
            assert count == 6
            assert len(active) == 6
            # Calling again must be idempotent (no duplicate subscriptions)
            count2 = inv.subscribe_to_all_invalidation_triggers()
            assert count2 == 0
            assert len(active) == 6
            inv.unsubscribe()
            assert active == []

    def test_rewiring_singleton_unsubscribes_previous_invalidator(self):
        import app.ai.cache_invalidation as ci

        active: list[tuple[object, object]] = []

        class FakeBus:
            def subscribe(self, etype, handler):
                active.append((etype, handler))

            def unsubscribe(self, etype, handler):
                if (etype, handler) in active:
                    active.remove((etype, handler))

        bus = FakeBus()
        prev = ci._cache_invalidator
        ci._cache_invalidator = None
        try:
            with patch("app.coordination.event_router.get_event_bus", return_value=bus):
                ci.wire_all_cache_invalidation_triggers(clear_gpu_memory=False)
                assert len(active) == 6
                ci.wire_promotion_to_cache_invalidation(clear_gpu_memory=False)
                # Previous 6 subscriptions must have been unsubscribed, leaving only the 1 new subscription
                assert len(active) == 1
                ci._cache_invalidator.unsubscribe()
                assert active == []
        finally:
            ci._cache_invalidator = prev

    def test_event_handlers_handle_none_payload_safely(self):
        from types import SimpleNamespace

        from app.ai.cache_invalidation import ModelPromotionCacheInvalidator

        inv = ModelPromotionCacheInvalidator(invalidation_cooldown_seconds=0.0, clear_gpu_memory=False)
        calls = {"eval_cache": 0, "export_cache": 0, "model_cache": 0}

        def _make_inv(name: str):
            def _clear() -> int:
                calls[name] += 1
                return 1

            return _clear

        inv._cache_invalidators = {name: _make_inv(name) for name in calls}
        event = SimpleNamespace(payload=None)
        inv._on_training_completed(event)
        inv._on_hyperparameter_updated(event)
        inv._on_optimization_completed(event)
        with patch.object(inv, "_emit_invalidation_event") as mock_emit:
            inv._on_regression_detected(event)
            inv._on_model_promoted(event)

        assert calls == {"eval_cache": 5, "export_cache": 4, "model_cache": 3}
        assert mock_emit.call_count == 2

    def test_unsubscribe_uses_the_bus_that_registered_the_handler(self):
        from unittest.mock import Mock, patch

        from app.ai.cache_invalidation import ModelPromotionCacheInvalidator

        first, second = Mock(), Mock()
        inv = ModelPromotionCacheInvalidator(clear_gpu_memory=False)
        with patch("app.coordination.event_router.get_event_bus", side_effect=[first, second]):
            assert inv.subscribe_to_promotion_events()
            inv.unsubscribe()
        first.unsubscribe.assert_called_once_with(*first.subscribe.call_args.args)
        second.unsubscribe.assert_not_called()
