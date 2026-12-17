"""Training code paths that used names never imported.

The April split of the training monolith dropped imports, so these paths
raised NameError the first time they ran:
- streaming training with prefetch (the default once the data passes
  RINGRIFT_AUTO_STREAMING_THRESHOLD_GB, 20 GB by default);
- the training stability monitor's gradient check (math).
"""

import importlib

import torch
import torch.nn as nn


def test_streaming_prefetch_loader_is_available_to_the_training_loop():
    module = importlib.import_module("app.training.train")
    from app.training.data_loader import prefetch_loader

    assert getattr(module, "prefetch_loader", None) is prefetch_loader


def test_stability_monitor_gradient_check_runs():
    from app.training.advanced_training import TrainingStabilityMonitor

    model = nn.Linear(3, 1)
    model(torch.ones(2, 3)).sum().backward()
    total_norm, warnings = TrainingStabilityMonitor().check_gradients(model)
    assert total_norm > 0
    assert warnings == []
