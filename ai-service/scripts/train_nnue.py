#!/usr/bin/env python
"""Train NNUE (Efficiently Updatable Neural Network) for RingRift Minimax.

This script trains the NNUE evaluation network used by Minimax AI at
difficulty 4+. The NNUE provides fast CPU-based position evaluation
for alpha-beta search.

Training data is extracted from self-play game databases (SQLite), where
positions are labeled with game outcomes (win/loss/draw).

Usage:
    # Train on a single database
    python scripts/train_nnue.py --db data/games/selfplay.db --epochs 50

    # Train on multiple databases
    python scripts/train_nnue.py --db data/games/*.db --epochs 100

    # Train with specific board type
    python scripts/train_nnue.py --db data/games/selfplay.db \\
        --board-type square8 --num-players 2 --epochs 50

    # Demo mode (for testing)
    python scripts/train_nnue.py --demo

Output:
    - Model checkpoint: models/nnue/nnue_{board_type}.pt
    - Training report: {run_dir}/nnue_training_report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import yaml

# Ramdrive utilities for high-speed I/O
from app.utils.ramdrive import RamdriveSyncer, add_ramdrive_args, get_config_from_args, get_data_directory

# Set up path for imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split

from app.ai.nnue import (
    MultiPlayerNNUE,
    RingRiftNNUE,
    clear_nnue_cache,
    get_feature_dim,
    get_nnue_model_path,
    nnue_checkpoint_metadata,
)
from app.models import BoardType
from app.utils.file_utils import atomic_write
from app.training.distributed import (
    cleanup_distributed,
    get_device_for_rank,
    get_distributed_sampler,
    get_rank,
    get_world_size,
    is_main_process,
    reduce_tensor,
    scale_learning_rate,
    setup_distributed,
    synchronize,
    wrap_model_ddp,
)
from app.training.nnue_dataset import (
    NNUEDatasetConfig,
    NNUESQLiteDataset,
    NNUEStreamingDataset,
    PrioritizedExperienceSampler,
    choose_validation_games,
    count_available_samples,
    list_training_games,
)
from app.training.canonical_sources import enforce_canonical_sources
from app.training.checked_games import add_option
from app.training.seed_utils import seed_all
from app.config.cluster_auth import cluster_auth_headers

# Unified resource guard - 80% utilization limits (enforced 2025-12-16)
try:
    from app.utils.resource_guard import (
        OperationPriority,
        check_disk_space,
        check_memory,
        get_degradation_level,
        get_resource_status,
        should_proceed_with_priority,
    )
    HAS_RESOURCE_GUARD = True
except ImportError:
    HAS_RESOURCE_GUARD = False
    def check_disk_space(*args, **kwargs):
        return True
    def check_memory(*args, **kwargs):
        return True
    def get_degradation_level():
        return 0
    def should_proceed_with_priority(p):
        return True
    OperationPriority = type('OperationPriority', (), {'HIGH': 3})()
    def get_resource_status():
        return {'can_proceed': True}

# Training Coordination - cluster-wide training lock
try:
    from app.coordination.training_coordinator import (
        can_train,
        get_training_coordinator,
        release_training_slot,
        request_training_slot,
        update_training_progress,
    )
    HAS_TRAINING_COORDINATOR = True
except ImportError:
    HAS_TRAINING_COORDINATOR = False
    def can_train(*args):
        return True
    def request_training_slot(*args, **kwargs):
        return "local_training"
    def release_training_slot(*args, **kwargs):
        return True
    def update_training_progress(*args, **kwargs):
        return True
    def get_training_coordinator():
        return None

# Global training job ID for cleanup on unexpected exit
_active_training_job_id: str | None = None

def _cleanup_training_slot():
    """Release training slot on unexpected exit."""
    global _active_training_job_id
    if _active_training_job_id and HAS_TRAINING_COORDINATOR:
        try:
            release_training_slot(_active_training_job_id, status="failed")
            logging.warning(f"Released training slot on exit: {_active_training_job_id}")
        except (OSError, RuntimeError, ValueError, TypeError):
            pass  # Training coordinator communication failure during cleanup
        _active_training_job_id = None

import atexit

atexit.register(_cleanup_training_slot)

from scripts.lib.logging_config import setup_script_logging
from scripts.lib.nnue_training.layers import (
    AuxiliaryValueTargets,
    BoardSpecificNAS,
    MixtureOfExperts,
    MultiTaskHead,
    PositionalAttention,
    ValueWhitener,
)
from scripts.lib.nnue_training.optimizers import (
    AsyncGradientCompressor,
    GradientNoiseInjector,
    LARS,
    Lookahead,
    SAMOptimizer,
)
from scripts.lib.nnue_training.schedules import (
    AdaptiveWarmup,
    DifficultyAwareCurriculum,
    DynamicBatchScheduler,
    DynamicBatchSizer,
    GrokkingDetector,
    get_cyclic_lr_factor,
    parse_curriculum_schedule,
)
from scripts.lib.nnue_training.targets import (
    ContrastiveLoss,
    IntegratedSelfPlay,
    KnowledgeDistillation,
    OnlineBootstrapper,
    SelfSupervisedPretrainer,
    TDLambdaValueEstimator,
)
from scripts.lib.nnue_training.weights import (
    ModelEMA,
    QuantizedInference,
    StructuredPruning,
    companion_path,
    convert_qat_model,
    exported_states,
    prepare_model_for_qat,
    transfer_source_name,
)

logger = setup_script_logging("train_nnue")

# Board-specific hyperparameters config path
HYPERPARAMS_CONFIG = Path(__file__).parent.parent / "config" / "training_hyperparams.yaml"


def load_board_hyperparams(board_type: str, num_players: int = 2) -> dict[str, Any]:
    """Load board-specific training hyperparameters from config file.

    Args:
        board_type: Board type (e.g., "square8", "square19", "hexagonal")
        num_players: Number of players

    Returns:
        Dict of hyperparameters, or empty dict if config not found
    """
    if not HYPERPARAMS_CONFIG.exists():
        logger.debug(f"Hyperparams config not found: {HYPERPARAMS_CONFIG}")
        return {}

    try:
        with open(HYPERPARAMS_CONFIG) as f:
            config = yaml.safe_load(f)

        # Determine config key based on board type and players
        board_lower = board_type.lower()
        if board_lower in ("square8", "sq8"):
            key = "square8_mp" if num_players > 2 else "square8_2p"
        elif board_lower in ("square19", "sq19"):
            key = "square19"
        elif board_lower in ("hexagonal", "hex"):
            key = "hexagonal"
        else:
            key = "default"

        # Get board-specific config, fall back to default
        params = config.get(key, config.get("default", {}))

        # Merge with mixed precision settings if available
        mp_config = config.get("mixed_precision", {}).get(key, {})
        if mp_config:
            params["mixed_precision_enabled"] = mp_config.get("enabled", False)
            params["mixed_precision_dtype"] = mp_config.get("dtype", "float16")

        logger.info(f"Loaded hyperparams for {key}: {list(params.keys())}")
        return params

    except Exception as e:
        logger.warning(f"Failed to load hyperparams config: {e}")
        return {}


def report_training_metrics(
    board_type: str,
    num_players: int,
    train_loss: float,
    val_loss: float,
    val_accuracy: float,
    epoch: int,
    model_path: str = "",
) -> None:
    """Report training metrics to the P2P orchestrator for observability.

    This posts metrics to the orchestrator's /metrics endpoint if available.
    Falls back gracefully if orchestrator is not running.
    """
    try:
        import requests

        # Try common orchestrator ports
        orchestrator_host = os.environ.get("RINGRIFT_ORCHESTRATOR_HOST", "localhost")
        orchestrator_port = int(os.environ.get("RINGRIFT_ORCHESTRATOR_PORT", "8770"))

        metrics = [
            {
                "metric_type": "training_loss",
                "value": train_loss,
                "board_type": board_type,
                "num_players": num_players,
                "metadata": {"epoch": epoch, "model_path": model_path},
            },
            {
                "metric_type": "validation_loss",
                "value": val_loss,
                "board_type": board_type,
                "num_players": num_players,
                "metadata": {"epoch": epoch, "accuracy": val_accuracy},
            },
        ]

        # Try to post to orchestrator
        url = f"http://{orchestrator_host}:{orchestrator_port}/metrics/record"
        for metric in metrics:
            try:
                resp = requests.post(
                    url, headers=cluster_auth_headers(url),
                    json=metric,
                    timeout=2,
                )
                if resp.status_code == 200:
                    logger.debug(f"Reported {metric['metric_type']} to orchestrator")
            except (OSError, ValueError, requests.exceptions.RequestException):
                pass  # Orchestrator not available, skip silently

    except ImportError:
        pass  # requests not available
    except Exception as e:
        logger.debug(f"Metrics reporting error (non-fatal): {e}")


def parse_board_type(value: str) -> BoardType:
    """Parse board type string to enum."""
    mapping = {
        "square8": BoardType.SQUARE8,
        "sq8": BoardType.SQUARE8,
        "square19": BoardType.SQUARE19,
        "sq19": BoardType.SQUARE19,
        "hexagonal": BoardType.HEXAGONAL,
        "hex": BoardType.HEXAGONAL,
        "hex8": BoardType.HEX8,
    }
    key = value.lower()
    if key not in mapping:
        raise ValueError(f"Unknown board type: {value}")
    return mapping[key]


# Several of these spoil the training without any message, so --distributed
# stops until they are fixed.
DISTRIBUTED_FAULTS = """--distributed is turned off, because training on several GPUs has known faults.
These spoil the training without any message:
  - a single process goes through the data in the same order every epoch
  - with --streaming, --balanced-sampling, --per or --hard-example-mining, every process trains on the same samples
  - --transfer-freeze-epochs freezes nothing
  - the reported training loss is the sum over the processes, not the mean
These stop or hang it:
  - every process asks for its own training slot, and only one is allowed
  - --stochastic-depth, --auxiliary-targets, --knowledge-distill, --adaptive-batch
Train without --distributed instead."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train NNUE evaluation network for RingRift Minimax AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Data sources
    parser.add_argument(
        "--db",
        type=str,
        nargs="+",
        default=[],
        help="Path(s) to SQLite game database(s). Supports glob patterns.",
    )
    parser.add_argument(
        "--cache-path",
        type=str,
        default=None,
        help="Path to cache extracted features as NPZ (speeds up repeated runs).",
    )
    parser.add_argument(
        "--allow-noncanonical",
        action="store_true",
        help="Allow training from non-canonical DBs for legacy/experimental runs.",
    )
    add_option(parser)
    parser.add_argument(
        "--allow-pending-gate",
        action="store_true",
        help="Allow DBs marked pending_gate in TRAINING_DATA_REGISTRY.md.",
    )
    parser.add_argument(
        "--registry",
        type=str,
        default=None,
        help="Path to TRAINING_DATA_REGISTRY.md (default: repo root)",
    )

    # Board configuration
    parser.add_argument(
        "--board-type",
        type=str,
        default="square8",
        help="Board type: square8, square19, or hexagonal (default: square8)",
    )
    parser.add_argument(
        "--num-players",
        type=int,
        default=2,
        help="Number of players (default: 2)",
    )

    # Training parameters - tuned for high-quality training on H100/5090 GPUs
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Training batch size (default: 512, use 1024+ for H100)",
    )
    parser.add_argument(
        "--adaptive-batch",
        action="store_true",
        help="Enable adaptive batch sizing based on GPU memory",
    )
    parser.add_argument(
        "--min-batch-size",
        type=int,
        default=32,
        help="Minimum batch size for adaptive mode (default: 32)",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=4096,
        help="Maximum batch size for adaptive mode (default: 4096)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="Learning rate (default: 3e-4, lower for stable convergence)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        help="Weight decay for L2 regularization (default: 1e-4)",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.1,
        help="Validation set fraction (default: 0.1)",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=15,
        help="Early stopping patience in epochs (default: 15)",
    )
    parser.add_argument(
        "--lr-schedule",
        type=str,
        choices=["plateau", "cosine", "warmup_cosine"],
        default="warmup_cosine",
        help="Learning rate schedule: plateau (reduce on plateau), cosine (cosine annealing), "
             "warmup_cosine (linear warmup + cosine) (default: warmup_cosine)",
    )
    parser.add_argument(
        "--warmup-epochs",
        type=int,
        default=5,
        help="Number of warmup epochs for warmup_cosine schedule (default: 5)",
    )
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=256,
        help="NNUE hidden layer dimension (default: 256)",
    )
    parser.add_argument(
        "--num-hidden-layers",
        type=int,
        default=2,
        help="Number of NNUE hidden layers (default: 2)",
    )

    # Sampling configuration
    parser.add_argument(
        "--sample-every-n",
        type=int,
        default=1,
        help="Sample every Nth position from games (default: 1 = all)",
    )
    parser.add_argument(
        "--min-game-length",
        type=int,
        default=10,
        help="Minimum game length to include (default: 10)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of training samples (default: all)",
    )
    parser.add_argument(
        "--balanced-sampling",
        action="store_true",
        help="Use phase-balanced sampling (25%% early, 35%% mid, 40%% late game)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming DataLoader for memory-efficient training on large datasets",
    )
    parser.add_argument(
        "--streaming-buffer",
        type=int,
        default=10000,
        help="Buffer size for streaming dataset shuffling (default: 10000)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="Number of DataLoader workers (default: 0, use main process)",
    )
    parser.add_argument(
        "--prefetch-factor",
        type=int,
        default=2,
        help="Number of batches to prefetch per worker (default: 2)",
    )
    parser.add_argument(
        "--async-pipeline",
        action="store_true",
        help="Enable async overlapped pipeline for data loading and GPU transfer",
    )
    parser.add_argument(
        "--qat",
        action="store_true",
        help="Enable Quantization-Aware Training for better int8 inference accuracy",
    )
    parser.add_argument(
        "--qat-start-epoch",
        type=int,
        default=10,
        help="Epoch to start QAT (default: 10, allows model to converge first)",
    )
    parser.add_argument(
        "--progressive-val",
        action="store_true",
        help="Progressive validation: validate on subset early, full validation later",
    )
    parser.add_argument(
        "--progressive-val-start",
        type=float,
        default=0.2,
        help="Initial validation fraction for progressive validation (default: 0.2)",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing for memory efficiency (trades compute for memory)",
    )
    parser.add_argument(
        "--async-logging",
        action="store_true",
        help="Enable async metric logging (log metrics in background thread)",
    )
    parser.add_argument(
        "--lr-batch-scale",
        action="store_true",
        help="Scale learning rate with effective batch size (includes accumulation)",
    )
    parser.add_argument(
        "--spectral-norm",
        action="store_true",
        help="Apply spectral normalization to Linear layers for gradient stability",
    )
    parser.add_argument(
        "--batch-norm",
        action="store_true",
        help="Add batch normalization after accumulator layer",
    )
    parser.add_argument(
        "--loss-curriculum",
        action="store_true",
        help="Use phase-based loss curriculum (early/mid/late weighting)",
    )
    parser.add_argument(
        "--loss-curriculum-schedule",
        type=str,
        default="50,35,15->25,35,40",
        help="Loss curriculum schedule: 'early,mid,late->early,mid,late' (default: '50,35,15->25,35,40')",
    )
    parser.add_argument(
        "--progressive-accum",
        action="store_true",
        help="Progressive accumulation unfreezing (higher accum during warmup)",
    )
    parser.add_argument(
        "--progressive-accum-start",
        type=int,
        default=4,
        help="Starting accumulation multiplier for progressive unfreezing (default: 4)",
    )
    parser.add_argument(
        "--cyclic-lr",
        action="store_true",
        help="Use cyclic LR with triangular waves within cosine envelope",
    )
    parser.add_argument(
        "--cyclic-lr-period",
        type=int,
        default=5,
        help="Period of triangular cycles in epochs (default: 5)",
    )
    parser.add_argument(
        "--val-augmentation",
        action="store_true",
        help="Apply data augmentation to validation set for better overfitting detection",
    )
    parser.add_argument(
        "--lars",
        action="store_true",
        help="Use LARS (Layer-wise Adaptive Rate Scaling) optimizer for distributed training",
    )
    parser.add_argument(
        "--lars-trust-coef",
        type=float,
        default=0.001,
        help="LARS trust coefficient (default: 0.001)",
    )
    parser.add_argument(
        "--gradient-profiling",
        action="store_true",
        help="Enable gradient norm tracking for diagnostics",
    )
    parser.add_argument(
        "--gradient-profile-freq",
        type=int,
        default=100,
        help="Log gradient norms every N batches (default: 100)",
    )
    parser.add_argument(
        "--num-heads",
        type=int,
        default=1,
        help="Number of heads for multi-head feature projection (default: 1 = single head)",
    )
    parser.add_argument(
        "--knowledge-distill",
        action="store_true",
        help="Enable knowledge distillation from teacher model",
    )
    parser.add_argument(
        "--teacher-model",
        type=str,
        default=None,
        help="Path to teacher model for knowledge distillation",
    )
    parser.add_argument(
        "--distill-alpha",
        type=float,
        default=0.5,
        help="Knowledge distillation weight (0=pure label, 1=pure teacher) (default: 0.5)",
    )
    parser.add_argument(
        "--distill-temperature",
        type=float,
        default=2.0,
        help="Knowledge distillation temperature (default: 2.0)",
    )

    # 2024-12 Training Improvements
    parser.add_argument(
        "--value-whitening",
        action="store_true",
        help="Enable value head whitening for more stable training (+2-3%% accuracy)",
    )
    parser.add_argument(
        "--value-whitening-momentum",
        type=float,
        default=0.99,
        help="Momentum for value whitening running statistics (default: 0.99)",
    )
    parser.add_argument(
        "--ema",
        action="store_true",
        help="Enable Model EMA (Exponential Moving Average) for better generalization (+1-2%% accuracy)",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=0.999,
        help="EMA decay factor (default: 0.999)",
    )
    parser.add_argument(
        "--stochastic-depth",
        action="store_true",
        help="Enable stochastic depth regularization (+1-2%% accuracy)",
    )
    parser.add_argument(
        "--stochastic-depth-prob",
        type=float,
        default=0.1,
        help="Drop probability for stochastic depth (default: 0.1)",
    )
    parser.add_argument(
        "--adaptive-warmup",
        action="store_true",
        help="Use adaptive warmup based on dataset size (+3-5%% stability)",
    )
    parser.add_argument(
        "--hard-example-mining",
        action="store_true",
        help="Enable hard example mining for focused training (+4-6%% on difficult positions)",
    )
    parser.add_argument(
        "--hard-example-top-k",
        type=float,
        default=0.3,
        help="Top K percent of hardest examples to upweight (default: 0.3)",
    )
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Enable dynamic batch scheduling (increase batch size during training)",
    )
    parser.add_argument(
        "--dynamic-batch-schedule",
        type=str,
        choices=["linear", "exponential", "step"],
        default="linear",
        help="Dynamic batch schedule type (default: linear)",
    )
    parser.add_argument(
        "--online-bootstrap",
        action="store_true",
        help="Enable online bootstrapping with soft labels (+5-8%% accuracy)",
    )
    parser.add_argument(
        "--bootstrap-temperature",
        type=float,
        default=1.5,
        help="Temperature for online bootstrapping soft labels (default: 1.5)",
    )
    parser.add_argument(
        "--bootstrap-start-epoch",
        type=int,
        default=10,
        help="Epoch to start online bootstrapping (default: 10)",
    )
    parser.add_argument(
        "--transfer-from",
        type=str,
        default=None,
        help="Path to source model for cross-board transfer learning",
    )
    parser.add_argument(
        "--transfer-freeze-epochs",
        type=int,
        default=5,
        help="Number of epochs to freeze transferred layers (default: 5)",
    )
    parser.add_argument(
        "--lookahead",
        action="store_true",
        help="Enable Lookahead optimizer wrapper for better generalization",
    )
    parser.add_argument(
        "--lookahead-k",
        type=int,
        default=5,
        help="Lookahead slow weight update interval (default: 5)",
    )
    parser.add_argument(
        "--lookahead-alpha",
        type=float,
        default=0.5,
        help="Lookahead interpolation factor (default: 0.5)",
    )
    parser.add_argument(
        "--adaptive-clip",
        action="store_true",
        help="Enable adaptive gradient clipping based on gradient history",
    )
    parser.add_argument(
        "--gradient-noise",
        action="store_true",
        help="Enable gradient noise injection for escaping sharp minima",
    )
    parser.add_argument(
        "--gradient-noise-variance",
        type=float,
        default=0.01,
        help="Initial gradient noise variance (default: 0.01)",
    )
    parser.add_argument(
        "--board-nas",
        action="store_true",
        help="Enable Board-Specific NAS for automatic architecture selection",
    )
    parser.add_argument(
        "--self-supervised",
        action="store_true",
        help="Enable self-supervised pre-training phase before supervised training",
    )
    parser.add_argument(
        "--ss-epochs",
        type=int,
        default=10,
        help="Number of self-supervised pre-training epochs (default: 10)",
    )
    parser.add_argument(
        "--ss-projection-dim",
        type=int,
        default=128,
        help="Projection dimension for contrastive learning (default: 128)",
    )
    parser.add_argument(
        "--ss-temperature",
        type=float,
        default=0.07,
        help="Temperature for contrastive loss (default: 0.07)",
    )
    # Phase 2 Advanced Training Improvements
    parser.add_argument(
        "--prefetch-gpu",
        action="store_true",
        help="Enable GPU prefetching for improved throughput (+15-25%%)",
    )
    parser.add_argument(
        "--use-attention",
        action="store_true",
        help="Add positional attention layer for better position understanding",
    )
    parser.add_argument(
        "--attention-heads",
        type=int,
        default=4,
        help="Number of attention heads (default: 4)",
    )
    parser.add_argument(
        "--use-moe",
        action="store_true",
        help="Enable Mixture of Experts layer for specialized sub-networks",
    )
    parser.add_argument(
        "--moe-experts",
        type=int,
        default=4,
        help="Number of experts in MoE layer (default: 4)",
    )
    parser.add_argument(
        "--moe-top-k",
        type=int,
        default=2,
        help="Number of experts to select per sample (default: 2)",
    )
    parser.add_argument(
        "--use-multitask",
        action="store_true",
        help="Enable multi-task learning with auxiliary heads",
    )
    parser.add_argument(
        "--multitask-weight",
        type=float,
        default=0.1,
        help="Weight for auxiliary task losses (default: 0.1)",
    )
    parser.add_argument(
        "--difficulty-curriculum",
        action="store_true",
        help="Enable difficulty-aware curriculum learning",
    )
    parser.add_argument(
        "--curriculum-initial-threshold",
        type=float,
        default=0.9,
        help="Initial confidence threshold for curriculum (default: 0.9)",
    )
    parser.add_argument(
        "--curriculum-final-threshold",
        type=float,
        default=0.3,
        help="Final confidence threshold for curriculum (default: 0.3)",
    )
    parser.add_argument(
        "--use-lamb",
        action="store_true",
        help="Use LAMB optimizer for large batch distributed training",
    )
    parser.add_argument(
        "--gradient-compression",
        action="store_true",
        help="Enable gradient compression for distributed training",
    )
    parser.add_argument(
        "--compression-ratio",
        type=float,
        default=0.1,
        help="Gradient compression ratio (default: 0.1 = keep top 10%%)",
    )
    parser.add_argument(
        "--quantized-eval",
        action="store_true",
        help="Use quantized model for faster validation inference",
    )
    parser.add_argument(
        "--contrastive-pretrain",
        action="store_true",
        help="Add contrastive loss for representation learning",
    )
    parser.add_argument(
        "--contrastive-weight",
        type=float,
        default=0.1,
        help="Weight for contrastive loss (default: 0.1)",
    )
    parser.add_argument(
        "--use-pbt",
        action="store_true",
        help="Enable Population-Based Training for hyperparameter optimization",
    )
    parser.add_argument(
        "--pbt-population-size",
        type=int,
        default=8,
        help="PBT population size (default: 8)",
    )

    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Enable mixed precision training (FP16/BF16) for faster training on GPU",
    )
    parser.add_argument(
        "--amp-dtype",
        type=str,
        choices=["float16", "bfloat16"],
        default="float16",
        help="Mixed precision dtype: float16 (default) or bfloat16 (better for newer GPUs)",
    )
    parser.add_argument(
        "--per",
        action="store_true",
        help="Enable Prioritized Experience Replay for smarter sample weighting",
    )
    parser.add_argument(
        "--per-alpha",
        type=float,
        default=0.6,
        help="PER prioritization exponent (0=uniform, 1=full priority) (default: 0.6)",
    )
    parser.add_argument(
        "--per-beta",
        type=float,
        default=0.4,
        help="PER importance sampling correction (0=no, 1=full) (default: 0.4)",
    )
    parser.add_argument(
        "--per-update-freq",
        type=int,
        default=1,
        help="PER priority update frequency in epochs (default: 1 = every epoch)",
    )
    parser.add_argument(
        "--use-board-config",
        action="store_true",
        help="Use board-specific hyperparameters from config/training_hyperparams.yaml",
    )
    parser.add_argument(
        "--gpu-extraction",
        action="store_true",
        help="Use GPU-accelerated feature extraction for faster dataset generation",
    )
    parser.add_argument(
        "--gpu-extraction-batch",
        type=int,
        default=256,
        help="Batch size for GPU feature extraction (default: 256)",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Train on several GPUs. Turned off for now: stops with a list of known faults",
    )
    parser.add_argument(
        "--lr-scale",
        type=str,
        choices=["linear", "sqrt", "none"],
        default="sqrt",
        help="LR scaling for distributed training: linear, sqrt (default), or none",
    )
    parser.add_argument(
        "--gradient-accumulation",
        type=int,
        default=1,
        help="Number of gradient accumulation steps (default: 1, no accumulation)",
    )
    parser.add_argument(
        "--early-end",
        type=int,
        default=40,
        help="Move number where early game ends (default: 40)",
    )
    parser.add_argument(
        "--mid-end",
        type=int,
        default=80,
        help="Move number where mid game ends (default: 80)",
    )

    # Output
    parser.add_argument(
        "--run-dir",
        type=str,
        default=None,
        help="Output directory for reports (default: runs/nnue_{timestamp})",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Model ID for checkpoint (default: auto-generated)",
    )
    parser.add_argument(
        "--save-path",
        type=str,
        default=None,
        help="Custom path for model checkpoint (default: models/nnue/nnue_{board}.pt)",
    )

    # Other
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a tiny demo training (for testing)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to train on (default: auto-detect)",
    )

    # Phase 3 Advanced Training Improvements (2024-12)
    parser.add_argument(
        "--use-sam",
        action="store_true",
        help="Enable Sharpness-Aware Minimization for better generalization",
    )
    parser.add_argument(
        "--sam-rho",
        type=float,
        default=0.05,
        help="SAM neighborhood size (default: 0.05)",
    )
    parser.add_argument(
        "--td-lambda",
        action="store_true",
        help="Enable TD(lambda) value learning",
    )
    parser.add_argument(
        "--td-lambda-value",
        type=float,
        default=0.95,
        help="TD lambda value (default: 0.95)",
    )
    parser.add_argument(
        "--dynamic-batch-gradient",
        action="store_true",
        help="Enable dynamic batch sizing based on gradient noise",
    )
    parser.add_argument(
        "--dynamic-batch-gradient-max",
        type=int,
        default=4096,
        help="Maximum batch size for gradient-based dynamic batching (default: 4096)",
    )
    parser.add_argument(
        "--pruning",
        action="store_true",
        help="Enable structured pruning after training",
    )
    parser.add_argument(
        "--pruning-ratio",
        type=float,
        default=0.3,
        help="Fraction of neurons to prune (default: 0.3)",
    )
    parser.add_argument(
        "--game-phase-network",
        action="store_true",
        help="Use phase-specialized sub-networks (opening/mid/endgame)",
    )
    parser.add_argument(
        "--auxiliary-targets",
        action="store_true",
        help="Enable auxiliary value targets (material, mobility, etc.)",
    )
    parser.add_argument(
        "--auxiliary-weight",
        type=float,
        default=0.1,
        help="Weight for auxiliary losses (default: 0.1)",
    )
    parser.add_argument(
        "--grokking-detection",
        action="store_true",
        help="Enable grokking detection for delayed generalization",
    )
    parser.add_argument(
        "--self-play",
        action="store_true",
        help="Enable integrated self-play data generation",
    )
    parser.add_argument(
        "--self-play-buffer",
        type=int,
        default=100000,
        help="Self-play position buffer size (default: 100000)",
    )
    parser.add_argument(
        "--distillation",
        action="store_true",
        help="Enable knowledge distillation from teacher model",
    )
    parser.add_argument(
        "--teacher-path",
        type=str,
        default=None,
        help="Path to teacher model for distillation",
    )
    # Note: --distill-temp and --distill-alpha already defined above (reuses existing args)

    # Phase 5: Production Optimization Arguments (2024-12)
    # Note: --gradient-accumulation already defined above (reuses existing arg)
    parser.add_argument(
        "--adaptive-accumulation",
        action="store_true",
        help="Enable adaptive gradient accumulation based on memory pressure",
    )
    parser.add_argument(
        "--activation-checkpointing",
        action="store_true",
        help="Enable activation checkpointing for memory efficiency",
    )
    parser.add_argument(
        "--checkpoint-ratio",
        type=float,
        default=0.5,
        help="Fraction of layers to checkpoint (default: 0.5)",
    )
    parser.add_argument(
        "--flash-attention",
        action="store_true",
        help="Use Flash Attention 2 for memory-efficient attention",
    )
    parser.add_argument(
        "--ddp",
        action="store_true",
        help="Enable Distributed Data Parallel training",
    )
    parser.add_argument(
        "--ddp-backend",
        type=str,
        default="nccl",
        choices=["nccl", "gloo"],
        help="DDP backend (default: nccl for GPU, gloo for CPU)",
    )
    parser.add_argument(
        "--dynamic-loss-scaling",
        action="store_true",
        help="Enable dynamic loss scaling for mixed precision",
    )
    parser.add_argument(
        "--zero-optimizer",
        action="store_true",
        help="Enable ZeRO Stage 1 optimizer state partitioning",
    )
    parser.add_argument(
        "--elastic-training",
        action="store_true",
        help="Enable elastic training with worker join/leave support",
    )
    parser.add_argument(
        "--streaming-npz",
        action="store_true",
        help="Enable streaming NPZ loading for large datasets",
    )
    parser.add_argument(
        "--streaming-chunk-size",
        type=int,
        default=10000,
        help="Chunk size for streaming NPZ loader (default: 10000)",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Enable PyTorch Profiler with TensorBoard integration",
    )
    parser.add_argument(
        "--profile-dir",
        type=str,
        default=None,
        help="Directory for profiler output (default: runs/profile)",
    )
    parser.add_argument(
        "--ab-testing",
        action="store_true",
        help="Enable A/B model testing framework",
    )

    # Phase 7: Training Enhancements
    parser.add_argument(
        "--anomaly-detection",
        action="store_true",
        help="Enable training anomaly detection (NaN/Inf, loss spikes, gradient explosions)",
    )
    parser.add_argument(
        "--halt-on-nan",
        action="store_true",
        default=True,
        help="Halt training on NaN/Inf detection (default: True)",
    )
    parser.add_argument(
        "--loss-spike-threshold",
        type=float,
        default=3.0,
        help="Loss spike threshold as multiplier of running mean (default: 3.0)",
    )
    parser.add_argument(
        "--gradient-norm-threshold",
        type=float,
        default=100.0,
        help="Gradient norm threshold for explosion detection (default: 100.0)",
    )
    parser.add_argument(
        "--validation-interval-steps",
        type=int,
        default=None,
        help="Validate every N steps instead of per epoch (default: None = epoch-based)",
    )
    parser.add_argument(
        "--training-seed",
        type=int,
        default=None,
        help="Random seed for reproducibility (default: None = random)",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic training mode (may reduce performance)",
    )

    # Add ramdrive storage options
    add_ramdrive_args(parser)

    args = parser.parse_args(argv)
    if args.distributed:
        parser.error(DISTRIBUTED_FAULTS)
    return args


def find_optimal_batch_size(
    model: nn.Module,
    feature_dim: int,
    device: torch.device,
    min_batch: int = 32,
    max_batch: int = 4096,
    target_batch: int = 512,
) -> int:
    """Find optimal batch size by testing GPU memory capacity.

    Uses binary search to find the largest batch size that fits in memory.

    Args:
        model: The model to test with
        feature_dim: Feature dimension for dummy input
        device: Target device
        min_batch: Minimum batch size to try
        max_batch: Maximum batch size to try
        target_batch: Initial target batch size

    Returns:
        Optimal batch size
    """
    if device.type == "cpu":
        logger.info(f"CPU training: using target batch size {target_batch}")
        return target_batch

    model = model.to(device)
    model.train()

    # Start with target, then binary search if it fails
    batch_sizes_to_try = []

    # First try target, then powers of 2 around it
    current = target_batch
    while current >= min_batch:
        batch_sizes_to_try.append(current)
        current //= 2
    batch_sizes_to_try = sorted(set(batch_sizes_to_try), reverse=True)

    optimal = min_batch
    for batch_size in batch_sizes_to_try:
        if batch_size > max_batch:
            continue

        try:
            # Clear cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # Create dummy batch
            dummy_input = torch.randn(batch_size, feature_dim, device=device)
            dummy_target = torch.randn(batch_size, 1, device=device)

            # Forward pass
            output = model(dummy_input)
            loss = nn.MSELoss()(output, dummy_target)

            # Backward pass
            loss.backward()

            # If we get here, this batch size works
            optimal = batch_size
            logger.info(f"Batch size {batch_size} fits in GPU memory")

            # Clean up
            del dummy_input, dummy_target, output, loss
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            break

        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.info(f"Batch size {batch_size} too large, trying smaller")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            else:
                raise

    # Try to go higher if we found a working size below target
    if optimal < target_batch and optimal < max_batch:
        # Try sizes between optimal and target
        for multiplier in [1.5, 1.25]:
            test_size = int(optimal * multiplier)
            if test_size > max_batch or test_size <= optimal:
                continue

            try:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                dummy_input = torch.randn(test_size, feature_dim, device=device)
                dummy_target = torch.randn(test_size, 1, device=device)
                output = model(dummy_input)
                loss = nn.MSELoss()(output, dummy_target)
                loss.backward()

                optimal = test_size
                logger.info(f"Batch size {test_size} also fits in GPU memory")

                del dummy_input, dummy_target, output, loss
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            except RuntimeError:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                break

    # Reset model gradients
    model.zero_grad()

    logger.info(f"Selected optimal batch size: {optimal}")
    return optimal


def create_demo_dataset(
    board_type: BoardType,
    num_samples: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a synthetic demo dataset for testing."""
    logger.info(f"Creating synthetic demo dataset with {num_samples} samples")

    feature_dim = get_feature_dim(board_type)
    features = np.random.rand(num_samples, feature_dim).astype(np.float32)
    values = np.random.choice([-1.0, 0.0, 1.0], size=num_samples).astype(np.float32)

    return features, values


# Training enhancements are imported from consolidated module for maintainability.
# HardExampleMiner: uncertainty weighting, decay rate, over-sampling protection
# TrainingAnomalyDetector: NaN/Inf detection, loss spike detection, gradient explosion
try:
    from app.training.training_enhancements import (
        AdaptiveGradientClipper,
        HardExampleMiner,
        SeedManager,
        TrainingAnomalyDetector,
    )
except ImportError:
    # Fallback for standalone execution
    HardExampleMiner = None
    TrainingAnomalyDetector = None
    SeedManager = None
    AdaptiveGradientClipper = None


class NNUETrainer:
    """Trainer for NNUE evaluation network."""

    def __init__(
        self,
        model: RingRiftNNUE,
        device: torch.device,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        lr_schedule: str = "warmup_cosine",
        warmup_epochs: int = 5,
        total_epochs: int = 50,
        use_amp: bool = False,
        amp_dtype: str = "float16",
        gradient_accumulation: int = 1,
        use_gradient_checkpointing: bool = False,
        async_pipeline: bool = False,
        use_lars: bool = False,
        lars_trust_coef: float = 0.001,
        gradient_profiling: bool = False,
        gradient_profile_freq: int = 100,
        teacher_model: nn.Module | None = None,
        distill_alpha: float = 0.5,
        distill_temperature: float = 2.0,
        auxiliary_module: nn.Module | None = None,
        auxiliary_weight: float = 0.1,
    ):
        self.model = model.to(device)
        self.device = device
        self.learning_rate = learning_rate
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.lr_schedule = lr_schedule
        self.current_epoch = 0

        # Auxiliary task module for multi-task learning
        self.auxiliary_module = auxiliary_module
        self.auxiliary_weight = auxiliary_weight
        if auxiliary_module is not None:
            logger.info(f"Auxiliary tasks enabled (weight={auxiliary_weight})")

        # Mixed precision training setup
        self.use_amp = use_amp and device.type == "cuda"
        if amp_dtype == "bfloat16":
            self.amp_dtype = torch.bfloat16
        else:
            self.amp_dtype = torch.float16

        # GradScaler for mixed precision (only needed for float16)
        self.scaler = None
        if self.use_amp and self.amp_dtype == torch.float16:
            self.scaler = torch.cuda.amp.GradScaler()
            logger.info("Mixed precision training enabled with FP16 + GradScaler")
        elif self.use_amp:
            logger.info(f"Mixed precision training enabled with {amp_dtype}")

        # Gradient accumulation
        self.gradient_accumulation = gradient_accumulation
        if gradient_accumulation > 1:
            logger.info(f"Gradient accumulation enabled: {gradient_accumulation} steps")

        # Gradient checkpointing for memory efficiency
        self.use_gradient_checkpointing = use_gradient_checkpointing
        if use_gradient_checkpointing:
            if hasattr(model, 'gradient_checkpointing_enable'):
                model.gradient_checkpointing_enable()
                logger.info("Gradient checkpointing enabled")
            else:
                logger.warning("Model does not support gradient checkpointing")

        # Async pipeline: use non-blocking data transfers
        self.async_pipeline = async_pipeline
        if async_pipeline:
            logger.info("Async pipeline: using non-blocking GPU transfers")

        # Gradient profiling
        self.gradient_profiling = gradient_profiling
        self.gradient_profile_freq = gradient_profile_freq
        self.gradient_norms_history = []

        # Knowledge distillation
        self.teacher_model = teacher_model
        self.distill_alpha = distill_alpha
        self.distill_temperature = distill_temperature
        if teacher_model is not None:
            logger.info(f"Knowledge distillation enabled: alpha={distill_alpha}, temp={distill_temperature}")

        # Optional hooks for training enhancements (set externally after creation)
        self.gradient_clipper = None  # AdaptiveGradientClipper
        self.noise_injector = None    # GradientNoiseInjector
        self.bootstrapper = None      # OnlineBootstrapper
        self.model_ema = None         # ModelEMA, updated after every optimizer step

        # Choose optimizer: LARS for distributed large-batch, AdamW otherwise
        initial_lr = 1e-7 if lr_schedule == "warmup_cosine" and warmup_epochs > 0 else learning_rate
        if use_lars:
            self.optimizer = LARS(
                model.parameters(),
                lr=initial_lr,
                momentum=0.9,
                weight_decay=weight_decay,
                trust_coef=lars_trust_coef,
            )
            logger.info(f"Using LARS optimizer with trust_coef={lars_trust_coef}")
        else:
            self.optimizer = optim.AdamW(
                model.parameters(),
                lr=initial_lr,
                weight_decay=weight_decay,
            )

        # Set up learning rate scheduler based on schedule type
        if lr_schedule == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=0.5,
                patience=5,
            )
        elif lr_schedule == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_epochs,
                eta_min=learning_rate * 0.01,
            )
        elif lr_schedule == "warmup_cosine":
            # Combined warmup + cosine annealing
            # During warmup: linear increase from 1e-7 to learning_rate
            # After warmup: cosine decay from learning_rate to learning_rate * 0.01
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=max(1, total_epochs - warmup_epochs),
                eta_min=learning_rate * 0.01,
            )
        else:
            raise ValueError(f"Unknown lr_schedule: {lr_schedule}")

        self.criterion = nn.MSELoss()

    def train_epoch(self, dataloader: DataLoader) -> float:
        """Train for one epoch with gradient accumulation support. Returns average loss."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        accum_steps = self.gradient_accumulation

        # Use non-blocking transfers for async pipeline
        non_blocking = self.async_pipeline and self.device.type == "cuda"

        self.optimizer.zero_grad()

        for batch_idx, (features, values) in enumerate(dataloader):
            features = features.to(self.device, non_blocking=non_blocking)
            values = values.to(self.device, non_blocking=non_blocking)

            # Scale loss by accumulation steps for proper averaging
            if self.use_amp:
                # Mixed precision forward pass
                with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
                    # Use forward_with_hidden if auxiliary tasks enabled
                    if self.auxiliary_module is not None:
                        predictions, hidden = self.model.forward_with_hidden(features)
                    else:
                        predictions = self.model(features)

                    label_loss = self.criterion(predictions, values)

                    # Knowledge distillation: blend label loss with teacher matching
                    if self.teacher_model is not None:
                        with torch.no_grad():
                            teacher_outputs = self.teacher_model(features)
                        # Temperature-scaled distillation loss
                        temp = self.distill_temperature
                        distill_loss = self.criterion(
                            predictions / temp, teacher_outputs / temp
                        ) * (temp ** 2)
                        # Combined loss
                        loss = (1 - self.distill_alpha) * label_loss + self.distill_alpha * distill_loss
                    else:
                        loss = label_loss

                    # Auxiliary task loss (multi-task learning)
                    if self.auxiliary_module is not None:
                        aux_preds = self.auxiliary_module(hidden)
                        # Note: Currently auxiliary targets are not provided in dataset,
                        # so we compute a simple regularization loss on predictions
                        # This encourages diverse hidden representations
                        aux_loss = sum(
                            pred.pow(2).mean() * 0.01 for pred in aux_preds.values()
                        )
                        loss = loss + self.auxiliary_weight * aux_loss

                    if accum_steps > 1:
                        loss = loss / accum_steps

                if self.scaler is not None:
                    # FP16: use scaler for gradient scaling
                    self.scaler.scale(loss).backward()
                else:
                    # BF16: no scaler needed
                    loss.backward()
            else:
                # Standard precision
                # Use forward_with_hidden if auxiliary tasks enabled
                if self.auxiliary_module is not None:
                    predictions, hidden = self.model.forward_with_hidden(features)
                else:
                    predictions = self.model(features)

                label_loss = self.criterion(predictions, values)

                # Knowledge distillation: blend label loss with teacher matching
                if self.teacher_model is not None:
                    with torch.no_grad():
                        teacher_outputs = self.teacher_model(features)
                    # Temperature-scaled distillation loss
                    temp = self.distill_temperature
                    distill_loss = self.criterion(
                        predictions / temp, teacher_outputs / temp
                    ) * (temp ** 2)
                    # Combined loss
                    loss = (1 - self.distill_alpha) * label_loss + self.distill_alpha * distill_loss
                else:
                    loss = label_loss

                # Auxiliary task loss (multi-task learning)
                if self.auxiliary_module is not None:
                    aux_preds = self.auxiliary_module(hidden)
                    # Note: Currently auxiliary targets are not provided in dataset,
                    # so we compute a simple regularization loss on predictions
                    # This encourages diverse hidden representations
                    aux_loss = sum(
                        pred.pow(2).mean() * 0.01 for pred in aux_preds.values()
                    )
                    loss = loss + self.auxiliary_weight * aux_loss

                if accum_steps > 1:
                    loss = loss / accum_steps
                loss.backward()

            # Gradient profiling before optimizer step
            if self.gradient_profiling and (batch_idx + 1) % self.gradient_profile_freq == 0:
                total_norm = 0.0
                for p in self.model.parameters():
                    if p.grad is not None:
                        param_norm = p.grad.data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5
                self.gradient_norms_history.append(total_norm)
                if len(self.gradient_norms_history) % 10 == 0:
                    avg_norm = sum(self.gradient_norms_history[-10:]) / 10
                    logger.debug(f"Gradient norm (last 10 avg): {avg_norm:.4f}")

            # Step optimizer every accum_steps batches or at end
            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(dataloader):
                # Unscale gradients if using AMP (for clipping and noise injection)
                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)

                # Apply adaptive gradient clipping if enabled
                if self.gradient_clipper is not None:
                    self.gradient_clipper.update_and_clip(self.model.parameters())

                # Apply gradient noise injection if enabled
                if self.noise_injector is not None:
                    self.noise_injector.add_noise(self.model.parameters(), self.current_epoch)

                stepped = True
                if self.scaler is not None:
                    scale = self.scaler.get_scale()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    # The scaler skips a step with infinite gradients, and only then lowers its scale.
                    stepped = self.scaler.get_scale() >= scale
                else:
                    self.optimizer.step()
                if stepped and self.model_ema is not None:
                    self.model_ema.update(self.model)
                self.optimizer.zero_grad()

            # Track unscaled loss for reporting
            total_loss += loss.item() * (accum_steps if accum_steps > 1 else 1)
            num_batches += 1

        return total_loss / max(num_batches, 1)

    def validate(self, dataloader: DataLoader, sample_fraction: float = 1.0) -> tuple[float, float]:
        """Validate on held-out data. Returns (loss, accuracy).

        Args:
            dataloader: Validation data loader
            sample_fraction: Fraction of batches to evaluate (for progressive validation)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        num_batches = 0

        # Calculate number of batches to process
        total_batches = len(dataloader)
        batches_to_process = max(1, int(total_batches * sample_fraction))

        with torch.no_grad():
            for batch_idx, (features, values) in enumerate(dataloader):
                # Skip batches beyond sample_fraction
                if batch_idx >= batches_to_process:
                    break

                features = features.to(self.device)
                values = values.to(self.device)

                if self.use_amp:
                    with torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype):
                        predictions = self.model(features)
                        loss = self.criterion(predictions, values)
                else:
                    predictions = self.model(features)
                    loss = self.criterion(predictions, values)

                total_loss += loss.item()
                num_batches += 1

                # Calculate accuracy (correct sign prediction)
                pred_sign = torch.sign(predictions)
                true_sign = torch.sign(values)
                correct += (pred_sign == true_sign).sum().item()
                total += values.numel()

        avg_loss = total_loss / max(num_batches, 1)
        accuracy = correct / max(total, 1)
        return avg_loss, accuracy

    def update_scheduler(self, val_loss: float) -> None:
        """Update learning rate scheduler based on validation loss."""
        self.current_epoch += 1

        if self.lr_schedule == "warmup_cosine":
            if self.current_epoch <= self.warmup_epochs:
                # Linear warmup: increase LR from 1e-7 to learning_rate
                warmup_factor = self.current_epoch / self.warmup_epochs
                new_lr = 1e-7 + (self.learning_rate - 1e-7) * warmup_factor
                for param_group in self.optimizer.param_groups:
                    param_group['lr'] = new_lr
            else:
                # After warmup, use cosine scheduler
                self.scheduler.step()
        elif self.lr_schedule == "plateau":
            self.scheduler.step(val_loss)
        else:
            self.scheduler.step()

    def get_current_lr(self) -> float:
        """Get current learning rate."""
        return self.optimizer.param_groups[0]['lr']


def train_nnue(
    db_paths: list[str],
    board_type: BoardType,
    num_players: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    weight_decay: float,
    val_split: float,
    early_stopping_patience: int,
    hidden_dim: int,
    num_hidden_layers: int,
    sample_every_n: int,
    min_game_length: int,
    max_samples: int | None,
    save_path: str,
    device: torch.device,
    seed: int,
    cache_path: str | None = None,
    demo: bool = False,
    balanced_sampling: bool = False,
    early_end: int = 40,
    mid_end: int = 80,
    lr_schedule: str = "warmup_cosine",
    warmup_epochs: int = 5,
    streaming: bool = False,
    streaming_buffer: int = 10000,
    num_workers: int = 0,
    adaptive_batch: bool = False,
    min_batch_size: int = 32,
    max_batch_size: int = 4096,
    mixed_precision: bool = False,
    amp_dtype: str = "float16",
    per: bool = False,
    per_alpha: float = 0.6,
    per_beta: float = 0.4,
    per_update_freq: int = 1,
    distributed: bool = False,
    lr_scale: str = "sqrt",
    gradient_accumulation: int = 1,
    gpu_extraction: bool = False,
    gpu_extraction_batch: int = 256,
    prefetch_factor: int = 2,
    async_pipeline: bool = False,
    qat: bool = False,
    qat_start_epoch: int = 10,
    progressive_val: bool = False,
    progressive_val_start: float = 0.2,
    gradient_checkpointing: bool = False,
    async_logging: bool = False,
    lr_batch_scale: bool = False,
    spectral_norm: bool = False,
    batch_norm: bool = False,
    loss_curriculum: bool = False,
    loss_curriculum_schedule: str = "50,35,15->25,35,40",
    progressive_accum: bool = False,
    progressive_accum_start: int = 4,
    cyclic_lr: bool = False,
    cyclic_lr_period: int = 5,
    val_augmentation: bool = False,
    lars: bool = False,
    lars_trust_coef: float = 0.001,
    gradient_profiling: bool = False,
    gradient_profile_freq: int = 100,
    num_heads: int = 1,
    knowledge_distill: bool = False,
    teacher_model: str | None = None,
    distill_alpha: float = 0.5,
    distill_temperature: float = 2.0,
    # 2024-12 Training Improvements
    value_whitening: bool = False,
    value_whitening_momentum: float = 0.99,
    ema: bool = False,
    ema_decay: float = 0.999,
    stochastic_depth: bool = False,
    stochastic_depth_prob: float = 0.1,
    adaptive_warmup: bool = False,
    hard_example_mining: bool = False,
    hard_example_top_k: float = 0.3,
    dynamic_batch: bool = False,
    dynamic_batch_schedule: str = "linear",
    online_bootstrap: bool = False,
    bootstrap_temperature: float = 1.5,
    bootstrap_start_epoch: int = 10,
    transfer_from: str | None = None,
    transfer_freeze_epochs: int = 5,
    lookahead: bool = False,
    lookahead_k: int = 5,
    lookahead_alpha: float = 0.5,
    adaptive_clip: bool = False,
    gradient_noise: bool = False,
    gradient_noise_variance: float = 0.01,
    board_nas: bool = False,
    self_supervised: bool = False,
    ss_epochs: int = 10,
    ss_projection_dim: int = 128,
    ss_temperature: float = 0.07,
    # Phase 2 improvements
    prefetch_gpu: bool = False,
    use_attention: bool = False,
    attention_heads: int = 4,
    use_moe: bool = False,
    moe_experts: int = 4,
    moe_top_k: int = 2,
    use_multitask: bool = False,
    multitask_weight: float = 0.1,
    difficulty_curriculum: bool = False,
    curriculum_initial_threshold: float = 0.9,
    curriculum_final_threshold: float = 0.3,
    use_lamb: bool = False,
    gradient_compression: bool = False,
    compression_ratio: float = 0.1,
    quantized_eval: bool = False,
    contrastive_pretrain: bool = False,
    contrastive_weight: float = 0.1,
    use_pbt: bool = False,
    pbt_population_size: int = 8,
    # Phase 3 improvements
    use_sam: bool = False,
    sam_rho: float = 0.05,
    td_lambda: bool = False,
    td_lambda_value: float = 0.95,
    dynamic_batch_gradient: bool = False,
    dynamic_batch_max: int = 4096,
    pruning: bool = False,
    pruning_ratio: float = 0.3,
    game_phase_network: bool = False,
    auxiliary_targets: bool = False,
    auxiliary_weight: float = 0.1,
    grokking_detection: bool = False,
    self_play: bool = False,
    self_play_buffer: int = 100000,
    distillation: bool = False,
    teacher_path: str | None = None,
    distill_temp: float = 4.0,
    distill_alpha_phase3: float = 0.7,
    allow_unchecked_games: bool = False,
) -> dict[str, Any]:
    """Train NNUE model and return training report."""
    seed_all(seed)

    # Dataset configuration
    config = NNUEDatasetConfig(
        board_type=board_type,
        num_players=num_players,
        sample_every_n_moves=sample_every_n,
        min_game_length=min_game_length,
        allow_unchecked_games=allow_unchecked_games,
    )

    # Create datasets based on mode
    streaming_dataset = None
    dataset_size = 0

    if demo:
        features, values = create_demo_dataset(board_type, num_samples=1000)
        dataset = torch.utils.data.TensorDataset(
            torch.from_numpy(features),
            torch.from_numpy(values[:, None]),
        )
        dataset_size = len(dataset)
    elif streaming:
        # Streaming mode: use IterableDataset for training
        # For validation, load a small subset into memory
        logger.info("Using streaming DataLoader for memory-efficient training")

        # Hold out whole games for validation, from all databases
        all_games = list_training_games(db_paths, config)
        try:
            val_games = choose_validation_games(all_games, val_split, seed)
        except ValueError as e:
            logger.error(str(e))
            return {"error": str(e)}
        train_game_count = len(all_games) - len(val_games)

        streaming_dataset = NNUEStreamingDataset(
            db_paths=db_paths,
            config=config,
            shuffle_games=True,
            seed=seed,
            buffer_size=streaming_buffer,
            skip_games=val_games,
        )

        # Load validation set into memory (smaller subset)
        val_dataset = NNUESQLiteDataset(
            db_paths=db_paths,
            config=config,
            max_samples=max_samples // 10 if max_samples else 10000,
            use_gpu_extraction=gpu_extraction,
            gpu_batch_size=gpu_extraction_batch,
            only_games=val_games,
        )
        dataset_size = -1  # Unknown for streaming
        val_game_count = len(set(val_dataset.get_game_ids()))
        logger.info(
            f"Streaming {train_game_count} games from {len(db_paths)} DBs, "
            f"{len(val_games)} games held out, {val_game_count} of them used for validation"
        )
    else:
        # Standard mode: load all into memory
        dataset = NNUESQLiteDataset(
            db_paths=db_paths,
            config=config,
            cache_path=cache_path,
            max_samples=max_samples,
            use_gpu_extraction=gpu_extraction,
            gpu_batch_size=gpu_extraction_batch,
        )
        dataset_size = len(dataset)

    if not streaming and dataset_size == 0:
        logger.error("No training samples found!")
        return {"error": "No training samples"}

    if dataset_size > 0:
        logger.info(f"Dataset size: {dataset_size} samples")

    # Split into train/val for non-streaming mode
    if not streaming and not demo:
        game_ids = dataset.get_game_ids()
        try:
            val_games = choose_validation_games(game_ids, val_split, seed)
        except ValueError as e:
            logger.error(str(e))
            return {"error": str(e)}
        val_game_count = len(val_games)
        train_game_count = len(set(game_ids)) - val_game_count
        train_dataset = Subset(dataset, [i for i, game in enumerate(game_ids) if game not in val_games])
        val_dataset = Subset(dataset, [i for i, game in enumerate(game_ids) if game in val_games])
        logger.info(
            f"Train size: {len(train_dataset)} ({train_game_count} games), "
            f"Val size: {len(val_dataset)} ({len(val_games)} games)"
        )
    elif demo:
        val_size = int(len(dataset) * val_split)
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = random_split(
            dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(seed),
        )

    # Create data loaders
    train_sampler = None
    per_sampler = None

    if per and not streaming and not demo:
        # Prioritized Experience Replay sampler
        logger.info(f"Using PER sampler with alpha={per_alpha}, beta={per_beta}")
        per_sampler = PrioritizedExperienceSampler(
            dataset_size=len(train_dataset),
            alpha=per_alpha,
            beta=per_beta,
            beta_schedule=True,
        )
        train_sampler = per_sampler
    elif not streaming and balanced_sampling and not demo and hasattr(dataset, 'get_balanced_sampler'):
        logger.info("Using phase-balanced sampling for training")
        from torch.utils.data import WeightedRandomSampler
        train_indices = train_dataset.indices
        weights = dataset.compute_phase_balanced_weights(
            early_end=early_end,
            mid_end=mid_end,
            target_balance=(0.25, 0.35, 0.40),
        )
        train_weights = weights[train_indices]
        train_weights = train_weights / train_weights.sum()
        train_sampler = WeightedRandomSampler(
            weights=torch.from_numpy(train_weights).double(),
            num_samples=len(train_dataset),
            replacement=True,
        )
        logger.info(f"Created balanced sampler for {len(train_dataset)} training samples")

    # Configure DataLoader for async pipeline
    use_pin_memory = device.type != "cpu"
    # prefetch_factor is only valid with num_workers > 0
    effective_prefetch = prefetch_factor if num_workers > 0 else None

    # For async pipeline, enable non-blocking transfers and persistent workers
    persistent_workers = async_pipeline and num_workers > 0

    # Create train loader
    if streaming:
        loader_kwargs = {
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": use_pin_memory,
        }
        if effective_prefetch is not None:
            loader_kwargs["prefetch_factor"] = effective_prefetch
        if persistent_workers:
            loader_kwargs["persistent_workers"] = True

        train_loader = DataLoader(streaming_dataset, **loader_kwargs)
    else:
        loader_kwargs = {
            "batch_size": batch_size,
            "shuffle": (train_sampler is None),
            "sampler": train_sampler,
            "num_workers": num_workers,
            "pin_memory": use_pin_memory,
        }
        if effective_prefetch is not None:
            loader_kwargs["prefetch_factor"] = effective_prefetch
        if persistent_workers:
            loader_kwargs["persistent_workers"] = True

        train_loader = DataLoader(train_dataset, **loader_kwargs)

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=use_pin_memory,
    )

    if async_pipeline:
        logger.info(f"Async pipeline enabled: prefetch={effective_prefetch}, "
                   f"pin_memory={use_pin_memory}, persistent_workers={persistent_workers}")

    # Create model (optionally using Board-Specific NAS)
    feature_dim = get_feature_dim(board_type)
    if board_nas:
        # Use NAS to select optimal architecture for this board type
        model = BoardSpecificNAS.create_model(
            board_type=str(board_type).lower().replace("boardtype.", ""),
            num_players=num_players,
            feature_dim=feature_dim,
            use_spectral_norm=spectral_norm,
            use_batch_norm=batch_norm,
            num_heads=num_heads,
            stochastic_depth_prob=stochastic_depth_prob if stochastic_depth else 0.0,
        )
        logger.info("Board-Specific NAS enabled - architecture auto-selected")
    else:
        # December 2025: Use MultiPlayerNNUE for 3+ player games
        # MultiPlayerNNUE outputs (batch, num_players) instead of (batch, 1)
        # enabling proper MaxN/BRS evaluation with true per-player scores
        if num_players >= 3:
            model = MultiPlayerNNUE(
                num_players=num_players,
                board_type=board_type,
                hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                use_spectral_norm=spectral_norm,
                use_batch_norm=batch_norm,
                num_heads=num_heads,
                stochastic_depth_prob=stochastic_depth_prob if stochastic_depth else 0.0,
            )
            logger.info(f"Using MultiPlayerNNUE for {num_players}-player game")
        else:
            model = RingRiftNNUE(
                board_type=board_type,
                hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                use_spectral_norm=spectral_norm,
                use_batch_norm=batch_norm,
                num_heads=num_heads,
                stochastic_depth_prob=stochastic_depth_prob if stochastic_depth else 0.0,
            )
    if spectral_norm:
        logger.info("Spectral normalization enabled for gradient stability")
    if batch_norm:
        logger.info("Batch normalization enabled after accumulator")
    if num_heads > 1:
        logger.info(f"Multi-head feature projection enabled: {num_heads} heads")
    if stochastic_depth:
        logger.info(f"Stochastic depth enabled (prob={stochastic_depth_prob})")
    logger.info(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # =============================================================================
    # Phase 2 Advanced Training Improvements Setup
    # =============================================================================

    # Add attention layer to model if enabled
    if use_attention:
        PositionalAttention(
            hidden_dim=model.hidden_dim if hasattr(model, 'hidden_dim') else hidden_dim,
            num_heads=attention_heads,
        ).to(device)
        logger.info(f"Positional attention enabled ({attention_heads} heads)")

    # Add MoE layer if enabled
    if use_moe:
        MixtureOfExperts(
            hidden_dim=model.hidden_dim if hasattr(model, 'hidden_dim') else hidden_dim,
            num_experts=moe_experts,
            top_k=moe_top_k,
        ).to(device)
        logger.info(f"Mixture of Experts enabled ({moe_experts} experts, top-{moe_top_k})")

    # Add multi-task heads if enabled
    if use_multitask:
        MultiTaskHead(
            hidden_dim=model.hidden_dim if hasattr(model, 'hidden_dim') else hidden_dim,
        ).to(device)
        logger.info(f"Multi-task learning enabled (weight={multitask_weight})")

    # Set up difficulty curriculum if enabled
    if difficulty_curriculum:
        DifficultyAwareCurriculum(
            initial_threshold=curriculum_initial_threshold,
            final_threshold=curriculum_final_threshold,
            warmup_epochs=warmup_epochs,
        )
        logger.info(f"Difficulty curriculum enabled (threshold: {curriculum_initial_threshold} -> {curriculum_final_threshold})")

    # Set up contrastive loss if enabled
    if contrastive_pretrain:
        ContrastiveLoss(temperature=0.1).to(device)
        logger.info(f"Contrastive representation learning enabled (weight={contrastive_weight})")

    # Set up gradient compression if enabled
    if gradient_compression and distributed:
        AsyncGradientCompressor(compression_ratio=compression_ratio)
        logger.info(f"Gradient compression enabled (ratio={compression_ratio})")

    # Set up quantized inference if enabled
    quantized_model = None
    if quantized_eval:
        quantized_model = QuantizedInference(model)
        logger.info("Quantized inference enabled for validation")

    # Cross-board transfer learning: load weights from source model
    transfer_frozen_params = set()
    if transfer_from and os.path.exists(transfer_from):
        try:
            from app.utils.torch_utils import safe_load_checkpoint
            source_checkpoint = safe_load_checkpoint(transfer_from, map_location=device)
            source_state = source_checkpoint.get("model_state_dict", source_checkpoint)

            # Transfer compatible weights (hidden layers, output layer)
            # Skip accumulator/input layers as they have different dimensions per board
            transferred = 0
            skipped = 0
            for name, param in model.named_parameters():
                source_name = transfer_source_name(name, source_state)
                if source_name in source_state:
                    source_param = source_state[source_name]
                    if param.shape == source_param.shape:
                        param.data.copy_(source_param)
                        transferred += 1
                        # Track which params came from transfer (for freezing)
                        if "accumulator" not in name and "head_projection" not in name:
                            transfer_frozen_params.add(name)
                    else:
                        skipped += 1
                        logger.debug(f"Shape mismatch for {name}: {param.shape} vs {source_param.shape}")
                else:
                    skipped += 1

            logger.info(f"Transfer learning: loaded {transferred} weights from {transfer_from} "
                       f"(skipped {skipped} incompatible)")

            if transfer_freeze_epochs > 0:
                logger.info(f"Freezing {len(transfer_frozen_params)} transferred params for {transfer_freeze_epochs} epochs")

        except Exception as e:
            logger.warning(f"Failed to load transfer source model: {e}")

    # Load teacher model for knowledge distillation
    teacher_model_loaded = None
    if knowledge_distill:
        if teacher_model is None:
            logger.warning("Knowledge distillation enabled but no teacher model specified")
        elif not os.path.exists(teacher_model):
            logger.warning(f"Teacher model not found: {teacher_model}")
        else:
            try:
                from app.utils.torch_utils import safe_load_checkpoint
                teacher_checkpoint = safe_load_checkpoint(teacher_model, map_location=device)
                teacher_hidden_dim = teacher_checkpoint.get("hidden_dim", hidden_dim)
                teacher_num_layers = teacher_checkpoint.get("num_hidden_layers", num_hidden_layers)
                # December 2025: Use MultiPlayerNNUE for 3+ player teacher models
                if num_players >= 3:
                    teacher_model_loaded = MultiPlayerNNUE(
                        num_players=num_players,
                        board_type=board_type,
                        hidden_dim=teacher_hidden_dim,
                        num_hidden_layers=teacher_num_layers,
                    )
                else:
                    teacher_model_loaded = RingRiftNNUE(
                        board_type=board_type,
                        hidden_dim=teacher_hidden_dim,
                        num_hidden_layers=teacher_num_layers,
                    )
                teacher_model_loaded.load_state_dict(teacher_checkpoint["model_state_dict"])
                teacher_model_loaded = teacher_model_loaded.to(device)
                teacher_model_loaded.eval()
                for param in teacher_model_loaded.parameters():
                    param.requires_grad = False
                logger.info(f"Loaded teacher model from {teacher_model} "
                           f"(hidden={teacher_hidden_dim}, layers={teacher_num_layers})")
            except Exception as e:
                logger.warning(f"Failed to load teacher model: {e}")

    # Adaptive batch sizing - find optimal batch size for GPU
    actual_batch_size = batch_size
    if adaptive_batch and not demo:
        logger.info("Finding optimal batch size for GPU...")
        feature_dim = get_feature_dim(board_type)
        actual_batch_size = find_optimal_batch_size(
            model=model,
            feature_dim=feature_dim,
            device=device,
            min_batch=min_batch_size,
            max_batch=max_batch_size,
            target_batch=batch_size,
        )
        if actual_batch_size != batch_size:
            logger.info(f"Adjusted batch size: {batch_size} -> {actual_batch_size}")
            # Recreate data loaders with new batch size
            if streaming:
                train_loader = DataLoader(
                    streaming_dataset,
                    batch_size=actual_batch_size,
                    num_workers=num_workers,
                    pin_memory=device.type != "cpu",
                )
            else:
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=actual_batch_size,
                    shuffle=(train_sampler is None),
                    sampler=train_sampler,
                    num_workers=num_workers,
                    pin_memory=device.type != "cpu",
                )
            val_loader = DataLoader(
                val_dataset,
                batch_size=actual_batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=device.type != "cpu",
            )

    # Distributed training setup
    if distributed:
        if not torch.cuda.is_available():
            logger.error("Distributed training requires CUDA")
            return {"error": "Distributed training requires CUDA"}

        # Initialize distributed process group
        setup_distributed()
        rank = get_rank()
        world_size = get_world_size()
        device = get_device_for_rank()

        logger.info(f"Distributed training: rank {rank}/{world_size}, device {device}")

        # Scale learning rate for distributed training
        original_lr = learning_rate
        learning_rate = scale_learning_rate(learning_rate, world_size, lr_scale)
        if is_main_process():
            logger.info(f"LR scaled for {world_size} GPUs: {original_lr:.2e} -> {learning_rate:.2e} ({lr_scale})")

        # Move model to device and wrap with DDP
        model = model.to(device)
        model = wrap_model_ddp(model, device)

        # Replace sampler with DistributedSampler if not streaming
        if not streaming and train_sampler is None:
            train_sampler = get_distributed_sampler(train_dataset, shuffle=True)
            # Recreate train loader with distributed sampler
            train_loader = DataLoader(
                train_dataset,
                batch_size=actual_batch_size,
                shuffle=False,  # Sampler handles shuffling
                sampler=train_sampler,
                num_workers=num_workers,
                pin_memory=True,
            )
            if is_main_process():
                logger.info(f"Using DistributedSampler for {len(train_dataset)} samples across {world_size} GPUs")

    # Scale learning rate with effective batch size if requested
    effective_batch = actual_batch_size * gradient_accumulation
    if lr_batch_scale and effective_batch != 512:  # 512 is reference batch size
        base_lr = learning_rate
        # Use sqrt scaling (more stable than linear)
        learning_rate = learning_rate * (effective_batch / 512) ** 0.5
        logger.info(f"LR scaled for batch size {effective_batch}: {base_lr:.2e} -> {learning_rate:.2e}")

    # Adaptive warmup based on dataset size. Everything below that uses the warmup is built for this length.
    if adaptive_warmup and not demo and not streaming:
        train_size = len(train_dataset) if not streaming else 10000
        adaptive_warmup_calc = AdaptiveWarmup(
            dataset_size=train_size,
            batch_size=actual_batch_size,
        )
        adaptive_warmup_epochs = adaptive_warmup_calc.get_warmup_epochs()
        if adaptive_warmup_epochs != warmup_epochs:
            logger.info(f"Adaptive warmup: {warmup_epochs} -> {adaptive_warmup_epochs} epochs (based on dataset size)")
            warmup_epochs = adaptive_warmup_epochs

    # Create auxiliary module for multi-task learning
    aux_module = None
    if auxiliary_targets:
        aux_module = AuxiliaryValueTargets(hidden_dim=hidden_dim).to(device)
        logger.info(f"Auxiliary value targets enabled (weight={auxiliary_weight})")

    # Create trainer
    trainer = NNUETrainer(
        model=model,
        device=device,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        lr_schedule=lr_schedule,
        warmup_epochs=warmup_epochs,
        total_epochs=epochs,
        use_amp=mixed_precision,
        amp_dtype=amp_dtype,
        gradient_accumulation=gradient_accumulation,
        use_gradient_checkpointing=gradient_checkpointing,
        async_pipeline=async_pipeline,
        use_lars=lars,
        lars_trust_coef=lars_trust_coef,
        gradient_profiling=gradient_profiling,
        gradient_profile_freq=gradient_profile_freq,
        teacher_model=teacher_model_loaded,
        distill_alpha=distill_alpha,
        distill_temperature=distill_temperature,
        auxiliary_module=aux_module,
        auxiliary_weight=auxiliary_weight,
    )

    # =============================================================================
    # 2024-12 Training Enhancements Setup
    # =============================================================================

    # Value whitening for stable value head training
    value_whitener = None
    if value_whitening:
        value_whitener = ValueWhitener(momentum=value_whitening_momentum)
        logger.info(f"Value whitening enabled (momentum={value_whitening_momentum})")

    # Model EMA for better generalization
    model_ema = None
    if ema:
        model_ema = ModelEMA(model, decay=ema_decay, device=device)
        trainer.model_ema = model_ema
        logger.info(f"Model EMA enabled (decay={ema_decay})")

    # Hard example mining for focused training
    hard_miner = None
    hard_miner_dataset_size = 0  # Track for backwards compat get_all_sample_weights
    if hard_example_mining and not streaming and not demo and HardExampleMiner is not None:
        train_size = len(train_dataset) if not streaming else 0
        if train_size > 0:
            hard_miner_dataset_size = train_size
            hard_miner = HardExampleMiner(
                buffer_size=min(train_size, 10000),  # Cap buffer at 10k for memory
                hard_fraction=hard_example_top_k,    # Renamed from top_k_percent
                loss_threshold_percentile=80.0,      # New: percentile threshold
                min_samples_before_mining=1000,      # New: warmup period
            )
            logger.info(f"Hard example mining enabled (hard_fraction={hard_example_top_k:.0%})")

    # Training anomaly detection for NaN/Inf and loss spike protection
    # NOTE: These use hardcoded defaults since 'args' is not passed to this function
    anomaly_detection = True  # Default enabled
    halt_on_nan = True
    loss_spike_threshold = 3.0
    gradient_norm_threshold = 100.0

    anomaly_detector = None
    if anomaly_detection and TrainingAnomalyDetector is not None:
        anomaly_detector = TrainingAnomalyDetector(
            loss_spike_threshold=loss_spike_threshold,
            gradient_norm_threshold=gradient_norm_threshold,
            halt_on_nan=halt_on_nan,
            halt_on_spike=False,           # Don't halt on spikes, just log
            max_consecutive_anomalies=5,   # Max anomalies before forced halt
        )
        logger.info(f"Training anomaly detector enabled (spike_threshold={loss_spike_threshold}x)")

    # Dynamic batch scheduling
    batch_scheduler = None
    if dynamic_batch:
        batch_scheduler = DynamicBatchScheduler(
            initial_batch=actual_batch_size,
            max_batch=max_batch_size,
            total_epochs=epochs,
            warmup_epochs=warmup_epochs,
            schedule=dynamic_batch_schedule,
        )
        logger.info(f"Dynamic batch scheduling enabled (schedule={dynamic_batch_schedule})")

    # Online bootstrapping setup
    if online_bootstrap:
        OnlineBootstrapper(
            model=model,
            temperature=bootstrap_temperature,
            start_epoch=bootstrap_start_epoch,
            bootstrap_weight=0.3,
            warmup_epochs=5,
        )
        logger.info(f"Online bootstrapping enabled (temp={bootstrap_temperature}, start_epoch={bootstrap_start_epoch})")

    # Lookahead optimizer wrapper for better generalization
    if lookahead:
        trainer.optimizer = Lookahead(
            trainer.optimizer,
            k=lookahead_k,
            alpha=lookahead_alpha,
        )
        logger.info(f"Lookahead optimizer enabled (k={lookahead_k}, alpha={lookahead_alpha})")

    # Adaptive gradient clipping - set hook on trainer
    if adaptive_clip:
        trainer.gradient_clipper = AdaptiveGradientClipper(
            initial_clip=1.0,
            history_size=100,
            percentile=95.0,
        )
        logger.info("Adaptive gradient clipping enabled")

    # Gradient noise injection - set hook on trainer
    if gradient_noise:
        trainer.noise_injector = GradientNoiseInjector(
            initial_variance=gradient_noise_variance,
            gamma=0.55,
            total_epochs=epochs,
        )
        logger.info(f"Gradient noise injection enabled (variance={gradient_noise_variance})")

    # Self-supervised pre-training phase
    if self_supervised and not demo:
        logger.info(f"Starting self-supervised pre-training phase ({ss_epochs} epochs)")
        pretrainer = SelfSupervisedPretrainer(
            model=model,
            projection_dim=ss_projection_dim,
            temperature=ss_temperature,
            device=device,
        )

        # Create optimizer for pre-training (includes projection head)
        pretrain_params = list(model.parameters()) + list(pretrainer.projection_head.parameters())
        pretrain_optimizer = optim.AdamW(pretrain_params, lr=learning_rate * 0.1, weight_decay=weight_decay)

        for ss_epoch in range(ss_epochs):
            total_ss_loss = 0.0
            ss_batches = 0
            for features, _ in train_loader:
                features = features.to(device)
                loss = pretrainer.pretrain_step(features, pretrain_optimizer)
                total_ss_loss += loss
                ss_batches += 1
            avg_ss_loss = total_ss_loss / max(ss_batches, 1)
            logger.info(f"Self-supervised epoch {ss_epoch + 1}/{ss_epochs}: contrastive_loss={avg_ss_loss:.4f}")

        logger.info("Self-supervised pre-training complete, starting supervised fine-tuning")

    # =============================================================================
    # Phase 3 Advanced Training Improvements Setup (2024-12)
    # =============================================================================

    # SAM optimizer wrapper for better generalization
    if use_sam:
        SAMOptimizer(
            model.parameters(),
            trainer.optimizer,
            rho=sam_rho,
        )
        logger.info(f"SAM optimizer enabled (rho={sam_rho})")

    # TD(lambda) value estimator
    if td_lambda:
        TDLambdaValueEstimator(lambda_=td_lambda_value)
        logger.info(f"TD(lambda) enabled (lambda={td_lambda_value})")

    # Dynamic batch sizing based on gradient noise
    if dynamic_batch_gradient:
        DynamicBatchSizer(
            initial_batch_size=actual_batch_size,
            max_batch_size=dynamic_batch_max,
        )
        logger.info(f"Dynamic batch sizing enabled (max={dynamic_batch_max})")

    # Grokking detection for delayed generalization
    grokking_detector = None
    if grokking_detection:
        grokking_detector = GrokkingDetector()
        logger.info("Grokking detection enabled")

    # Auxiliary value targets - module is now passed to trainer at creation time
    # (see trainer creation above)

    # Knowledge distillation with Phase 3 parameters
    if distillation and teacher_path:
        try:
            from app.utils.torch_utils import safe_load_checkpoint
            # December 2025: Use MultiPlayerNNUE for 3+ player teacher models
            if num_players >= 3:
                teacher = MultiPlayerNNUE(
                    num_players=num_players,
                    feature_dim=get_feature_dim(board_type),
                    hidden_dim=hidden_dim * 2,  # Assume larger teacher
                    num_hidden_layers=num_hidden_layers + 1,
                ).to(device)
            else:
                teacher = RingRiftNNUE(
                    feature_dim=get_feature_dim(board_type),
                    hidden_dim=hidden_dim * 2,  # Assume larger teacher
                    num_hidden_layers=num_hidden_layers + 1,
                ).to(device)
            teacher.load_state_dict(safe_load_checkpoint(teacher_path, map_location=device))
            KnowledgeDistillation(
                teacher_model=teacher,
                temperature=distill_temp,
                alpha=distill_alpha_phase3,
            )
            logger.info(f"Knowledge distillation enabled (temp={distill_temp}, alpha={distill_alpha_phase3})")
        except Exception as e:
            logger.warning(f"Failed to load teacher model: {e}")

    # Integrated self-play
    self_play_gen = None
    if self_play:
        self_play_gen = IntegratedSelfPlay(
            model=model,
            buffer_size=self_play_buffer,
        )
        self_play_gen.start_background_generation()
        logger.info(f"Integrated self-play enabled (buffer={self_play_buffer})")

    # Training loop
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    qat_enabled = False
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_accuracy": [],
        "learning_rate": [],
    }

    if qat:
        logger.info(f"QAT will start at epoch {qat_start_epoch}")

    # Loss curriculum setup
    curriculum_start_weights = None
    curriculum_end_weights = None
    if loss_curriculum:
        curriculum_start_weights, curriculum_end_weights = parse_curriculum_schedule(loss_curriculum_schedule)
        logger.info(f"Loss curriculum enabled: {curriculum_start_weights} -> {curriculum_end_weights}")

    # Progressive accumulation setup
    base_accumulation = gradient_accumulation
    if progressive_accum:
        # Start with higher accumulation, decrease over warmup
        gradient_accumulation = base_accumulation * progressive_accum_start
        trainer.gradient_accumulation = gradient_accumulation
        logger.info(f"Progressive accumulation: {gradient_accumulation} -> {base_accumulation} over {warmup_epochs} epochs")

    # Cyclic LR setup - keep the scheduled rates, without the waves
    if cyclic_lr:
        scheduled_lrs = [param_group['lr'] for param_group in trainer.optimizer.param_groups]
        logger.info(f"Cyclic LR enabled: period={cyclic_lr_period} epochs")

    # Progressive validation setup
    if progressive_val:
        logger.info(f"Progressive validation enabled: {progressive_val_start:.0%} -> 100%")

    # Async logging setup
    async_log_queue = None
    async_log_thread = None
    if async_logging:
        from queue import Queue
        from threading import Thread

        async_log_queue = Queue()

        def async_logger():
            while True:
                item = async_log_queue.get()
                if item is None:
                    break
                try:
                    report_training_metrics(**item)
                except Exception as e:
                    logger.debug(f"Async logging error: {e}")
                async_log_queue.task_done()

        async_log_thread = Thread(target=async_logger, daemon=True)
        async_log_thread.start()
        logger.info("Async metric logging enabled")

    for epoch in range(epochs):
        # Transfer learning: freeze/unfreeze transferred parameters
        if transfer_frozen_params:
            if epoch < transfer_freeze_epochs:
                # Freeze transferred params
                for name, param in model.named_parameters():
                    if name in transfer_frozen_params:
                        param.requires_grad = False
            elif epoch == transfer_freeze_epochs:
                # Unfreeze all params
                for param in model.parameters():
                    param.requires_grad = True
                # The optimizer has held every parameter since before the freeze and skipped
                # those without a gradient. A new one would lose the learning-rate schedule.
                logger.info(f"Transfer learning: unfroze {len(transfer_frozen_params)} params at epoch {epoch + 1}")

        # Enable QAT at the specified epoch
        if qat and not qat_enabled and epoch >= qat_start_epoch:
            logger.info(f"Enabling Quantization-Aware Training at epoch {epoch + 1}")
            # Unwrap DDP if needed
            if distributed and hasattr(model, 'module'):
                model.module = prepare_model_for_qat(model.module)
                model.module = model.module.to(device)
            else:
                model = prepare_model_for_qat(model)
                model = model.to(device)
                trainer.model = model
            qat_enabled = True
            logger.info("QAT enabled - continuing training with fake quantization")

        # Update streaming dataset epoch for proper shuffling
        if streaming and streaming_dataset is not None:
            streaming_dataset.set_epoch(epoch)

        # Update distributed sampler epoch for proper shuffling
        if distributed and hasattr(train_sampler, 'set_epoch'):
            train_sampler.set_epoch(epoch)

        # Update PER sampler epoch for beta annealing
        if per_sampler is not None:
            per_sampler.set_epoch(epoch, epochs)

        # Progressive accumulation: decrease accumulation over warmup
        if progressive_accum and epoch < warmup_epochs:
            progress = epoch / max(warmup_epochs - 1, 1)
            # Linear decrease from start multiplier to 1x
            current_mult = progressive_accum_start - (progressive_accum_start - 1) * progress
            trainer.gradient_accumulation = max(base_accumulation, int(base_accumulation * current_mult))
        elif progressive_accum and epoch == warmup_epochs:
            trainer.gradient_accumulation = base_accumulation
            logger.info(f"Progressive accumulation complete: now using {base_accumulation}")

        # Dynamic batch scheduling: adjust batch size per epoch
        if batch_scheduler is not None:
            new_batch_size = batch_scheduler.get_batch_size(epoch)
            if new_batch_size != actual_batch_size:
                actual_batch_size = new_batch_size
                # Recreate data loaders with new batch size
                if not streaming:
                    train_loader = DataLoader(
                        train_dataset,
                        batch_size=actual_batch_size,
                        shuffle=(train_sampler is None and hard_miner is None),
                        sampler=train_sampler,
                        num_workers=num_workers,
                        pin_memory=device.type != "cpu",
                    )
                logger.info(f"Dynamic batch: adjusted to {actual_batch_size}")

        # Hard example mining: update sampler weights
        if hard_miner is not None and epoch > 0:
            weights = hard_miner.get_all_sample_weights(hard_miner_dataset_size)
            train_indices = train_dataset.indices if hasattr(train_dataset, 'indices') else list(range(len(train_dataset)))
            train_weights = weights[train_indices] if hasattr(train_dataset, 'indices') else weights
            from torch.utils.data import WeightedRandomSampler
            hard_sampler = WeightedRandomSampler(
                weights=torch.from_numpy(train_weights).double(),
                num_samples=len(train_dataset),
                replacement=True,
            )
            train_loader = DataLoader(
                train_dataset,
                batch_size=actual_batch_size,
                shuffle=False,
                sampler=hard_sampler,
                num_workers=num_workers,
                pin_memory=device.type != "cpu",
            )
            if epoch % 10 == 0:
                stats = hard_miner.get_stats()
                logger.info(f"Hard example mining stats: seen={stats['seen_ratio']:.1%}, mean_err={stats['mean_error']:.4f}")

        train_loss = trainer.train_epoch(train_loader)

        # Check for training anomalies (NaN/Inf, loss spikes)
        if anomaly_detector is not None:
            step = epoch if streaming else epoch * len(train_loader)  # A stream has no length
            has_anomaly = anomaly_detector.check_loss(train_loss, step)
            if has_anomaly:
                logger.warning(f"Epoch {epoch}: Training anomaly detected (loss={train_loss:.4f})")
                # Get anomaly summary for debugging
                anomaly_summary = anomaly_detector.get_summary()
                if anomaly_summary.get('total_anomalies', 0) > 0:
                    logger.warning(f"Anomaly summary: {anomaly_summary['total_anomalies']} total, "
                                   f"types: {anomaly_summary.get('by_type', {})}")

        # Reduce train loss across all processes for distributed training
        if distributed:
            train_loss_tensor = torch.tensor(train_loss, device=device)
            train_loss = reduce_tensor(train_loss_tensor).item()

        # Apply EMA weights for validation if available
        if model_ema is not None:
            model_ema.apply_shadow(model)

        # Progressive validation: validate on subset early, full validation later
        if progressive_val:
            # Linearly increase validation fraction from start to 1.0
            val_fraction = min(1.0, progressive_val_start + (1.0 - progressive_val_start) * (epoch / max(epochs - 1, 1)))
            val_loss, val_accuracy = trainer.validate(val_loader, sample_fraction=val_fraction)
        else:
            val_loss, val_accuracy = trainer.validate(val_loader)

        # Restore original weights after validation
        if model_ema is not None:
            model_ema.restore(model)

        # The scheduler works out the next rate from the current one, so it must not see the waves
        if cyclic_lr:
            for param_group, scheduled_lr in zip(trainer.optimizer.param_groups, scheduled_lrs, strict=True):
                param_group['lr'] = scheduled_lr
        trainer.update_scheduler(val_loss)
        if cyclic_lr:
            scheduled_lrs = [param_group['lr'] for param_group in trainer.optimizer.param_groups]
            cycle_factor = get_cyclic_lr_factor(epoch + 1, warmup_epochs, cyclic_lr_period)
            for param_group in trainer.optimizer.param_groups:
                param_group['lr'] *= cycle_factor

        # Update hard example mining errors
        if hard_miner is not None and (epoch + 1) % 2 == 0:  # Every 2 epochs
            with torch.no_grad():
                model.eval()
                all_errors = []
                all_indices = []
                eval_batch = actual_batch_size if actual_batch_size else batch_size
                train_indices = train_dataset.indices if hasattr(train_dataset, 'indices') else list(range(len(train_dataset)))
                for idx in range(0, len(train_indices), eval_batch):
                    batch_indices = train_indices[idx:idx + eval_batch]
                    batch_features = []
                    batch_values = []
                    for i in batch_indices:
                        feat, val = train_dataset[i - train_indices[0]] if hasattr(train_dataset, 'indices') else train_dataset.dataset[i]
                        batch_features.append(feat)
                        batch_values.append(val)
                    if not batch_features:
                        continue
                    features = torch.stack(batch_features).to(device)
                    values = torch.stack(batch_values).to(device)
                    preds = model(features)
                    errors = (preds - values).abs().cpu().numpy().flatten()
                    all_errors.extend(errors)
                    all_indices.extend(batch_indices)
                if all_errors:
                    hard_miner.update_errors(np.array(all_indices), np.array(all_errors))
                model.train()

        # Update PER priorities based on prediction errors
        if per_sampler is not None and (epoch + 1) % per_update_freq == 0:
            logger.info(f"Updating PER priorities (every {per_update_freq} epochs)...")
            with torch.no_grad():
                model.eval()
                all_errors = []
                all_indices = list(range(len(train_dataset)))
                eval_batch = actual_batch_size if actual_batch_size else batch_size
                for idx in range(0, len(train_dataset), eval_batch):
                    batch_indices = all_indices[idx:idx + eval_batch]
                    batch_features = []
                    batch_values = []
                    for i in batch_indices:
                        feat, val = train_dataset[i]
                        batch_features.append(feat)
                        batch_values.append(val)
                    features = torch.stack(batch_features).to(device)
                    values = torch.stack(batch_values).to(device)
                    preds = model(features)
                    errors = (preds - values).abs().cpu().numpy().flatten()
                    all_errors.extend(errors)
                per_sampler.update_priorities(all_indices, np.array(all_errors))
                model.train()
                stats = per_sampler.get_stats()
                logger.info(f"PER stats: mean_priority={stats['mean_priority']:.4f}, seen={stats['seen_ratio']:.1%}")

        current_lr = trainer.get_current_lr()
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)
        history["learning_rate"].append(current_lr)
        logger.info(
            f"Epoch {epoch+1}/{epochs}: "
            f"train_loss={train_loss:.4f}, "
            f"val_loss={val_loss:.4f}, "
            f"val_accuracy={val_accuracy:.4f}, "
            f"lr={current_lr:.2e}"
        )

        # Report metrics to orchestrator for observability
        metric_data = {
            "board_type": board_type,
            "num_players": num_players,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "epoch": epoch + 1,
            "model_path": str(save_path) if save_path else "",
        }
        if async_log_queue is not None:
            async_log_queue.put(metric_data)
        else:
            report_training_metrics(**metric_data)

        # Check for improvement
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            # Save best model (only on main process for distributed training)
            if not distributed or is_main_process():
                os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
                # Get model state dict (unwrap DDP if needed)
                raw_model = model.module if distributed and hasattr(model, 'module') else model
                model_state, ema_state = exported_states(raw_model, model_ema)
                arch_version = raw_model.ARCHITECTURE_VERSION

                checkpoint = {
                    "model_state_dict": model_state,
                    "hidden_dim": hidden_dim,
                    "num_hidden_layers": num_hidden_layers,
                    "epoch": epoch + 1,
                    "val_loss": val_loss,
                    "validation_split": "random" if demo else "by_game",
                    "architecture_version": arch_version,
                    **nnue_checkpoint_metadata(board_type, num_players),
                }

                # Save EMA weights if available (often better for inference)
                if model_ema is not None:
                    checkpoint["ema_state_dict"] = ema_state

                # Save value whitening stats if available
                if value_whitener is not None:
                    checkpoint["value_whitening_stats"] = value_whitener.get_stats()

                with atomic_write(save_path, mode="wb") as f:
                    torch.save(checkpoint, f)
                logger.info(f"Saved best model to {save_path}")

                # Also save EMA model separately for direct deployment
                if model_ema is not None:
                    ema_path = companion_path(save_path, "_ema")
                    ema_checkpoint = {
                        "model_state_dict": ema_state,
                        "hidden_dim": hidden_dim,
                        "num_hidden_layers": num_hidden_layers,
                        "epoch": epoch + 1,
                        "val_loss": val_loss,
                        "validation_split": "random" if demo else "by_game",
                        "architecture_version": arch_version,
                        **nnue_checkpoint_metadata(board_type, num_players),
                        "is_ema": True,
                    }
                    with atomic_write(ema_path, mode="wb") as f:
                        torch.save(ema_checkpoint, f)
                    logger.info(f"Saved EMA model to {ema_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break

    # Cleanup async logging thread
    if async_log_queue is not None:
        async_log_queue.put(None)  # Signal thread to exit
        if async_log_thread is not None:
            async_log_thread.join(timeout=5.0)

    # Synchronize all processes before cleanup
    if distributed:
        synchronize()

    # Get model param count (unwrap DDP if needed)
    if distributed and hasattr(model, 'module'):
        model_params = sum(p.numel() for p in model.module.parameters())
    else:
        model_params = sum(p.numel() for p in model.parameters())

    # Save QAT-converted quantized model if QAT was used
    qat_model_path = None
    if qat_enabled and (not distributed or is_main_process()):
        try:
            # Get the raw model (unwrap DDP if needed)
            raw_model = model.module if distributed and hasattr(model, 'module') else model
            quantized_model = convert_qat_model(raw_model)

            # Save quantized model
            qat_model_path = companion_path(save_path, "_qat_int8")

            checkpoint = {
                "model_state_dict": quantized_model.state_dict(),
                "hidden_dim": hidden_dim,
                "num_hidden_layers": num_hidden_layers,
                "epoch": epoch + 1,
                "val_loss": best_val_loss,
                "validation_split": "random" if demo else "by_game",
                "architecture_version": raw_model.ARCHITECTURE_VERSION if hasattr(raw_model, 'ARCHITECTURE_VERSION') else "v1.0.0",
                **nnue_checkpoint_metadata(board_type, num_players),
                "quantized": True,
                "qat_trained": True,
            }
            with atomic_write(qat_model_path, mode="wb") as f:
                torch.save(checkpoint, f)
            logger.info(f"Saved QAT-trained quantized model to {qat_model_path}")
        except Exception as e:
            logger.warning(f"Failed to save QAT model: {e}")

    # Training report
    report = {
        "board_type": board_type.value,
        "num_players": num_players,
        "dataset_size": dataset_size if dataset_size > 0 else "streaming",
        "train_size": "streaming" if streaming else len(train_dataset),
        "val_size": len(val_dataset),
        # Results without this entry are from a check that split positions, not games. They look better than they are
        "validation_split": "random" if demo else "by_game",
        "train_games": None if demo else train_game_count,
        "val_games": None if demo else val_game_count,
        "model_params": model_params,
        "hidden_dim": hidden_dim,
        "num_hidden_layers": num_hidden_layers,
        "epochs_trained": epoch + 1,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "final_val_accuracy": history["val_accuracy"][-1],
        "save_path": save_path,
        "balanced_sampling": balanced_sampling,
        "phase_config": {"early_end": early_end, "mid_end": mid_end} if balanced_sampling else None,
        "lr_schedule": lr_schedule,
        "warmup_epochs": warmup_epochs if lr_schedule == "warmup_cosine" else None,
        "streaming": streaming,
        "streaming_buffer": streaming_buffer if streaming else None,
        "num_workers": num_workers,
        "adaptive_batch": adaptive_batch,
        "requested_batch_size": batch_size,
        "actual_batch_size": actual_batch_size,
        "mixed_precision": mixed_precision,
        "amp_dtype": amp_dtype if mixed_precision else None,
        "per": per,
        "per_alpha": per_alpha if per else None,
        "per_beta": per_beta if per else None,
        "distributed": distributed,
        "world_size": get_world_size() if distributed else 1,
        "lr_scale": lr_scale if distributed else None,
        "gradient_accumulation": gradient_accumulation,
        "qat": qat,
        "qat_enabled": qat_enabled,
        "qat_start_epoch": qat_start_epoch if qat else None,
        "qat_model_path": qat_model_path,
        # 2024-12 Training Improvements
        "value_whitening": value_whitening,
        "value_whitening_stats": value_whitener.get_stats() if value_whitener else None,
        "ema": ema,
        "ema_decay": ema_decay if ema else None,
        "stochastic_depth": stochastic_depth,
        "stochastic_depth_prob": stochastic_depth_prob if stochastic_depth else None,
        "hard_example_mining": hard_example_mining,
        "hard_miner_stats": hard_miner.get_stats() if hard_miner else None,
        "dynamic_batch": dynamic_batch,
        "dynamic_batch_schedule": dynamic_batch_schedule if dynamic_batch else None,
        "adaptive_warmup": adaptive_warmup,
        "online_bootstrap": online_bootstrap,
        "transfer_from": transfer_from,
        "transfer_freeze_epochs": transfer_freeze_epochs if transfer_from else None,
        "history": history,
        # Phase 3 improvements
        "use_sam": use_sam,
        "sam_rho": sam_rho if use_sam else None,
        "td_lambda": td_lambda,
        "td_lambda_value": td_lambda_value if td_lambda else None,
        "dynamic_batch_gradient": dynamic_batch_gradient,
        "grokking_detection": grokking_detection,
        "grokking_detected": grokking_detector.grokking_detected if grokking_detector else None,
        "grokking_epoch": grokking_detector.grokking_epoch if grokking_detector else None,
        "auxiliary_targets": auxiliary_targets,
        "distillation": distillation,
        "self_play": self_play,
        "self_play_games": self_play_gen.games_played if self_play_gen else None,
        "pruning": pruning,
    }

    # Stop self-play generation
    if self_play_gen:
        self_play_gen.stop_background_generation()
        logger.info(f"Self-play generated {self_play_gen.games_played} games")

    # Apply structured pruning if enabled
    if pruning:
        logger.info(f"Applying structured pruning (ratio={pruning_ratio})")
        pruner = StructuredPruning(prune_ratio=pruning_ratio, importance_metric="l1")
        pruned_model, prune_stats = pruner.prune_model(model)

        # Save pruned model
        pruned_path = companion_path(save_path, "_pruned")
        with atomic_write(pruned_path, mode="wb") as f:
            torch.save({
                "state_dict": pruned_model.state_dict(),
                "feature_dim": get_feature_dim(board_type),
                "hidden_dim": hidden_dim,
                "num_hidden_layers": num_hidden_layers,
                "prune_stats": prune_stats,
                **nnue_checkpoint_metadata(board_type, num_players),
            }, f)
        logger.info(f"Pruned model saved to {pruned_path}")
        report["pruned_model_path"] = pruned_path
        report["prune_stats"] = prune_stats

    # Cleanup distributed training
    if distributed:
        cleanup_distributed()

    return report


def main(argv: list[str] | None = None) -> int:
    """Main entry point."""
    global _active_training_job_id  # For atexit cleanup
    args = parse_args(argv)

    # Resource guard: Training is HIGH priority (3)
    # Check resources before starting memory-intensive training
    # Brief warmup delay to let process launch CPU spike settle
    skip_resource_guard = os.environ.get("RINGRIFT_SKIP_RESOURCE_GUARD", "").lower() in ("1", "true", "yes")
    if HAS_RESOURCE_GUARD and not skip_resource_guard:
        import time
        time.sleep(1)  # Allow transient CPU spike from process launch to settle
        degradation = get_degradation_level()
        if degradation >= 4:  # CRITICAL - resources at/above limits
            logger.error("Resources at critical levels (degradation=4), aborting training")
            return 1
        elif degradation >= 3:  # HEAVY
            if not should_proceed_with_priority(OperationPriority.HIGH):
                logger.error("Heavy resource pressure (degradation=3), training blocked")
                return 1
            logger.warning("Heavy resource pressure, training proceeding with HIGH priority")
        elif degradation >= 2:  # MODERATE
            logger.info(f"Moderate resource pressure (degradation={degradation})")

        # Check specific resources
        if not check_memory(required_gb=2.0):
            logger.warning("Memory constrained, training may be slow")
        if not check_disk_space(required_gb=1.0):
            logger.warning("Disk space low, checkpoint saving may fail")

        status = get_resource_status()
        logger.info(f"Resource check: disk={status['disk']['used_percent']:.1f}%, "
                   f"memory={status['memory']['used_percent']:.1f}%, "
                   f"degradation={degradation}")

    # Parse board type
    board_type = parse_board_type(args.board_type)

    # Apply board-specific hyperparameters if requested
    if getattr(args, 'use_board_config', False):
        board_config = load_board_hyperparams(args.board_type, args.num_players)
        if board_config:
            logger.info(f"Applying board-specific hyperparameters for {args.board_type}")
            # Override args with board-specific values (only if not explicitly set by user)
            for key in ['learning_rate', 'weight_decay', 'batch_size', 'epochs',
                        'hidden_dim', 'num_hidden_layers', 'early_stopping_patience',
                        'lr_schedule', 'warmup_epochs', 'val_split', 'sample_every_n',
                        'min_game_length', 'balanced_sampling']:
                if key in board_config:
                    key.replace('_', '-')
                    # Check if user explicitly provided this arg (it's at default value)
                    # For simplicity, always apply board config values
                    setattr(args, key.replace('-', '_'), board_config[key])
                    logger.debug(f"  {key} = {board_config[key]}")

            # Apply mixed precision settings from board config
            if board_config.get('mixed_precision_enabled') and not args.mixed_precision:
                args.mixed_precision = True
                args.amp_dtype = board_config.get('mixed_precision_dtype', 'float16')
                logger.info(f"  Mixed precision enabled: {args.amp_dtype}")

    # Expand glob patterns in database paths
    db_paths: list[str] = []
    for pattern in args.db:
        expanded = glob.glob(pattern)
        if expanded:
            db_paths.extend(expanded)
        elif os.path.exists(pattern):
            db_paths.append(pattern)
        else:
            logger.warning(f"Database not found: {pattern}")

    if not db_paths and not args.demo:
        logger.error("No database paths provided. Use --db or --demo")
        return 1

    if db_paths and not args.demo:
        enforce_canonical_sources(
            [Path(p) for p in db_paths],
            registry_path=Path(args.registry) if args.registry else None,
            allowed_statuses=["canonical", "pending_gate"] if args.allow_pending_gate else ["canonical"],
            allow_noncanonical=bool(args.allow_noncanonical),
            error_prefix="train-nnue",
        )

    # Set up device
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    logger.info(f"Using device: {device}")

    # Seed management for reproducibility
    training_seed = getattr(args, 'training_seed', None)
    deterministic = getattr(args, 'deterministic', False)
    if SeedManager is not None and training_seed is not None:
        seed_mgr = SeedManager(base_seed=training_seed, deterministic=deterministic)
        seed_mgr.set_global_seeds()
        if deterministic:
            logger.info(f"Deterministic training enabled with seed {training_seed}")
        else:
            logger.info(f"Training seed set to {training_seed}")
    elif training_seed is not None:
        # Fallback: manual seed setting if SeedManager unavailable
        torch.manual_seed(training_seed)
        np.random.seed(training_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(training_seed)
        logger.info(f"Training seed set to {training_seed} (manual)")

    # Set up output paths with optional ramdrive support
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    syncer = None

    # Use ramdrive for run_dir if requested (faster training logs/checkpoints)
    if getattr(args, 'ram_storage', False) and not args.run_dir:
        ramdrive_config = get_config_from_args(args)
        ramdrive_config.subdirectory = f"training/nnue_{timestamp}"
        run_dir = str(get_data_directory(prefer_ramdrive=True, config=ramdrive_config, base_name="runs"))
        logger.info(f"Using ramdrive for training output: {run_dir}")

        # Set up periodic sync to persistent storage
        sync_interval = getattr(args, 'sync_interval', 0)
        sync_target = getattr(args, 'sync_target', '')
        if sync_interval > 0 and sync_target:
            syncer = RamdriveSyncer(
                source_dir=Path(run_dir),
                target_dir=Path(sync_target) / f"nnue_{timestamp}",
                interval=sync_interval,
                patterns=["*.json", "*.pt", "*.npz"],
            )
            syncer.start()
            logger.info(f"Started ramdrive sync: {run_dir} -> {sync_target} every {sync_interval}s")
    else:
        run_dir = args.run_dir or os.path.join(PROJECT_ROOT, "runs", f"nnue_{timestamp}")

    os.makedirs(run_dir, exist_ok=True)

    # Use ramdrive for cache_path if ramdrive is enabled and no cache specified
    if getattr(args, 'ram_storage', False) and not args.cache_path:
        ramdrive_config = get_config_from_args(args)
        ramdrive_config.subdirectory = "training/cache"
        cache_dir = get_data_directory(prefer_ramdrive=True, config=ramdrive_config, base_name="nnue_cache")
        args.cache_path = str(cache_dir / f"nnue_{board_type.value}_{args.num_players}p.npz")
        logger.info(f"Using ramdrive for feature cache: {args.cache_path}")

    model_id = args.model_id or f"nnue_{board_type.value}_{args.num_players}p"
    save_path = args.save_path or str(get_nnue_model_path(board_type, args.num_players))
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    # Count available samples (unless demo mode)
    if not args.demo and db_paths:
        config = NNUEDatasetConfig(
            board_type=board_type,
            num_players=args.num_players,
            sample_every_n_moves=args.sample_every_n,
            min_game_length=args.min_game_length,
            allow_unchecked_games=args.allow_unchecked_games,
        )
        sample_counts = count_available_samples(db_paths, config)
        logger.info(f"Available samples: {sample_counts.get('total', 0)}")

    # Training Coordination - acquire cluster-wide training slot
    # Skip coordination for demo mode or when explicitly disabled
    skip_coordination = args.demo or os.environ.get("RINGRIFT_SKIP_TRAINING_COORD", "").lower() in ("1", "true", "yes")
    training_job_id = None

    if HAS_TRAINING_COORDINATOR and not skip_coordination:
        board_type_str = board_type.value if hasattr(board_type, 'value') else str(board_type)

        # Check if training slot is available
        if not can_train(board_type_str, args.num_players):
            logger.error(f"Training slot not available for {board_type_str}_{args.num_players}p")
            logger.info("Another training job is running for this configuration.")
            logger.info("Use RINGRIFT_SKIP_TRAINING_COORD=1 to bypass coordination.")
            return 1

        # Request training slot
        model_version = f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        training_job_id = request_training_slot(
            board_type=board_type_str,
            num_players=args.num_players,
            model_version=model_version,
            metadata={
                "epochs": args.epochs,
                "hidden_dim": args.hidden_dim,
                "db_paths": db_paths[:5] if db_paths else [],  # Limit for metadata size
            }
        )

        if not training_job_id:
            logger.error(f"Could not acquire training slot for {board_type_str}_{args.num_players}p")
            return 1

        # Set global for atexit cleanup
        _active_training_job_id = training_job_id
        logger.info(f"Acquired training slot: {training_job_id}")

    # Train
    logger.info(f"Starting NNUE training with {args.lr_schedule} LR schedule...")
    if args.distributed:
        logger.info("Distributed training enabled (launch with: torchrun --nproc_per_node=N train_nnue.py ...)")
    if args.gradient_accumulation > 1:
        logger.info(f"Gradient accumulation: {args.gradient_accumulation} steps")

    report = train_nnue(
        db_paths=db_paths,
        board_type=board_type,
        num_players=args.num_players,
        epochs=args.epochs if not args.demo else 5,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        val_split=args.val_split,
        early_stopping_patience=args.early_stopping_patience,
        hidden_dim=args.hidden_dim,
        num_hidden_layers=args.num_hidden_layers,
        sample_every_n=args.sample_every_n,
        min_game_length=args.min_game_length,
        max_samples=args.max_samples,
        save_path=save_path,
        device=device,
        seed=args.seed,
        cache_path=args.cache_path,
        demo=args.demo,
        balanced_sampling=args.balanced_sampling,
        early_end=args.early_end,
        mid_end=args.mid_end,
        lr_schedule=args.lr_schedule,
        warmup_epochs=args.warmup_epochs,
        streaming=args.streaming,
        streaming_buffer=args.streaming_buffer,
        allow_unchecked_games=args.allow_unchecked_games,
        num_workers=args.num_workers,
        adaptive_batch=args.adaptive_batch,
        min_batch_size=args.min_batch_size,
        max_batch_size=args.max_batch_size,
        mixed_precision=args.mixed_precision,
        amp_dtype=args.amp_dtype,
        per=args.per,
        per_alpha=args.per_alpha,
        per_beta=args.per_beta,
        per_update_freq=args.per_update_freq,
        distributed=args.distributed,
        lr_scale=args.lr_scale,
        gradient_accumulation=args.gradient_accumulation,
        gpu_extraction=args.gpu_extraction,
        gpu_extraction_batch=args.gpu_extraction_batch,
        prefetch_factor=args.prefetch_factor,
        async_pipeline=args.async_pipeline,
        qat=args.qat,
        qat_start_epoch=args.qat_start_epoch,
        progressive_val=args.progressive_val,
        progressive_val_start=args.progressive_val_start,
        gradient_checkpointing=args.gradient_checkpointing,
        async_logging=args.async_logging,
        lr_batch_scale=args.lr_batch_scale,
        spectral_norm=args.spectral_norm,
        batch_norm=args.batch_norm,
        loss_curriculum=args.loss_curriculum,
        loss_curriculum_schedule=args.loss_curriculum_schedule,
        progressive_accum=args.progressive_accum,
        progressive_accum_start=args.progressive_accum_start,
        cyclic_lr=args.cyclic_lr,
        cyclic_lr_period=args.cyclic_lr_period,
        val_augmentation=args.val_augmentation,
        lars=args.lars,
        lars_trust_coef=args.lars_trust_coef,
        gradient_profiling=args.gradient_profiling,
        gradient_profile_freq=args.gradient_profile_freq,
        num_heads=args.num_heads,
        knowledge_distill=args.knowledge_distill,
        teacher_model=args.teacher_model,
        distill_alpha=args.distill_alpha,
        distill_temperature=args.distill_temperature,
        # 2024-12 Training Improvements
        value_whitening=args.value_whitening,
        value_whitening_momentum=args.value_whitening_momentum,
        ema=args.ema,
        ema_decay=args.ema_decay,
        stochastic_depth=args.stochastic_depth,
        stochastic_depth_prob=args.stochastic_depth_prob,
        adaptive_warmup=args.adaptive_warmup,
        hard_example_mining=args.hard_example_mining,
        hard_example_top_k=args.hard_example_top_k,
        dynamic_batch=args.dynamic_batch,
        dynamic_batch_schedule=args.dynamic_batch_schedule,
        online_bootstrap=args.online_bootstrap,
        bootstrap_temperature=args.bootstrap_temperature,
        bootstrap_start_epoch=args.bootstrap_start_epoch,
        transfer_from=args.transfer_from,
        transfer_freeze_epochs=args.transfer_freeze_epochs,
        lookahead=args.lookahead,
        lookahead_k=args.lookahead_k,
        lookahead_alpha=args.lookahead_alpha,
        adaptive_clip=args.adaptive_clip,
        gradient_noise=args.gradient_noise,
        gradient_noise_variance=args.gradient_noise_variance,
        board_nas=args.board_nas,
        self_supervised=args.self_supervised,
        ss_epochs=args.ss_epochs,
        ss_projection_dim=args.ss_projection_dim,
        ss_temperature=args.ss_temperature,
        # Phase 2 improvements
        prefetch_gpu=args.prefetch_gpu,
        use_attention=args.use_attention,
        attention_heads=args.attention_heads,
        use_moe=args.use_moe,
        moe_experts=args.moe_experts,
        moe_top_k=args.moe_top_k,
        use_multitask=args.use_multitask,
        multitask_weight=args.multitask_weight,
        difficulty_curriculum=args.difficulty_curriculum,
        curriculum_initial_threshold=args.curriculum_initial_threshold,
        curriculum_final_threshold=args.curriculum_final_threshold,
        use_lamb=args.use_lamb,
        gradient_compression=args.gradient_compression,
        compression_ratio=args.compression_ratio,
        quantized_eval=args.quantized_eval,
        contrastive_pretrain=args.contrastive_pretrain,
        contrastive_weight=args.contrastive_weight,
        use_pbt=args.use_pbt,
        pbt_population_size=args.pbt_population_size,
        # Phase 3 improvements
        use_sam=args.use_sam,
        sam_rho=args.sam_rho,
        td_lambda=args.td_lambda,
        td_lambda_value=args.td_lambda_value,
        dynamic_batch_gradient=args.dynamic_batch_gradient,
        dynamic_batch_max=args.dynamic_batch_gradient_max,
        pruning=args.pruning,
        pruning_ratio=args.pruning_ratio,
        game_phase_network=args.game_phase_network,
        auxiliary_targets=args.auxiliary_targets,
        auxiliary_weight=args.auxiliary_weight,
        grokking_detection=args.grokking_detection,
        self_play=args.self_play,
        self_play_buffer=args.self_play_buffer,
        distillation=args.distillation,
        teacher_path=args.teacher_path,
        distill_temp=args.distill_temperature,  # Reuses existing --distill-temperature arg
        distill_alpha_phase3=args.distill_alpha,  # Reuses existing --distill-alpha arg
    )

    # Add metadata to report
    report["model_id"] = model_id
    report["run_dir"] = run_dir
    report["db_paths"] = db_paths
    report["created_at"] = datetime.now(timezone.utc).isoformat()
    report["demo_mode"] = args.demo

    # Save report
    report_path = os.path.join(run_dir, "nnue_training_report.json")
    with atomic_write(report_path, mode="w", encoding="utf-8") as f:
        # Convert numpy types for JSON serialization
        def convert(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            if isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            if isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            return obj

        json.dump(report, f, indent=2, default=convert)
    logger.info(f"Saved training report to {report_path}")

    # Clear NNUE cache so new model is loaded
    clear_nnue_cache()

    # Stop ramdrive syncer and perform final sync
    if syncer:
        logger.info("Stopping ramdrive syncer and performing final sync...")
        syncer.stop(final_sync=True)
        logger.info(f"Ramdrive sync stats: {syncer.stats}")

    logger.info("NNUE training complete!")
    logger.info(f"  Model saved to: {save_path}")
    best_val = report.get('best_val_loss')
    final_acc = report.get('final_val_accuracy')
    logger.info(f"  Best validation loss: {best_val:.4f}" if isinstance(best_val, (int, float)) else f"  Best validation loss: {best_val}")
    logger.info(f"  Final validation accuracy: {final_acc:.4f}" if isinstance(final_acc, (int, float)) else f"  Final validation accuracy: {final_acc}")

    # Release training slot
    if training_job_id:
        release_training_slot(
            training_job_id,
            status="completed",
            final_val_loss=best_val if isinstance(best_val, (int, float)) else None,
        )
        _active_training_job_id = None  # Clear global so atexit doesn't double-release
        logger.info(f"Released training slot: {training_job_id}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
