"""Focused tests for app.errors package exports."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest


def test_package_dir_lists_key_public_exports() -> None:
    module = importlib.import_module("app.errors")

    expected = {
        "ErrorCode",
        "RingRiftError",
        "DiskSpaceError",
        "SSHError",
        "SyncIntegrityError",
        "ModelVersioningError",
        "EmergencyHaltError",
        "FatalError",
        "RecoverableError",
        "NonRecoverableError",
    }

    assert expected.issubset(set(module.__all__))
    for name in expected:
        assert hasattr(module, name)
        assert name in dir(module)


def test_package_dir_covers_declared_public_surface() -> None:
    module = importlib.import_module("app.errors")

    assert len(module.__all__) == len(set(module.__all__))
    assert set(module.__all__).issubset(set(dir(module)))


def test_training_uses_the_errors_that_the_rest_of_the_program_catches() -> None:
    """fault_tolerance.py used classes of its own, which "except RetryableError" didn't catch."""
    errors = importlib.import_module("app.errors")
    fault_tolerance = importlib.import_module("app.training.fault_tolerance")

    handler = fault_tolerance.TrainingErrorHandler(max_retries=1)
    with pytest.raises(errors.RetryableError), handler.safe_training_step(batch_size=64):
        raise RuntimeError("CUDA out of memory")
    with pytest.raises(errors.NonRetryableError):
        handler.handle_oom(handler.min_batch_size)


def test_no_file_is_hidden_by_a_package_of_the_same_name() -> None:
    """Python takes app/errors/ and never reads app/errors.py beside it, without any notice."""
    ai_service = Path(__file__).resolve().parents[3]
    hidden = [
        str(path.relative_to(ai_service))
        for folder in ("app", "scripts")
        for path in (ai_service / folder).rglob("*.py")
        if (path.with_suffix("") / "__init__.py").exists()
    ]
    assert hidden == []
