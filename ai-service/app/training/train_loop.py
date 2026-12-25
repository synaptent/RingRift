"""Training Loop - Self-play, training, and evaluation iteration.

This module provides the main training loop that iterates between:
1. **Self-play**: Generate games using current best model
2. **Training**: Train on accumulated game data
3. **Evaluation**: Test against baselines and promote if better

The loop integrates with the OptimizedTrainingPipeline (when available) for:
- Export caching to avoid redundant NPZ generation
- Curriculum feedback to adjust data selection
- Health monitoring for pipeline state
- Distributed locks for cluster coordination

Usage:
    from app.training.train_loop import run_training_loop
    from app.training.config import TrainConfig

    # Basic usage with defaults
    run_training_loop()

    # Custom configuration
    config = TrainConfig(
        board_type="hex8",
        num_players=2,
        epochs_per_iteration=20,
        games_per_iteration=500,
    )
    run_training_loop(config=config)

Integration:
    - Started with ``python -m app.training.train_loop`` (docker/Dockerfile.training).
      scripts/run_training_loop.py is a separate loop and does not call this module
    - Emits training events for feedback loop
    - Supports GPU-parallel selfplay via generate_dataset_gpu_parallel

See Also:
    - app.training.optimized_pipeline for enhanced pipeline features
    - app.training.train for core training logic
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random as py_random
import shutil
import tempfile

from app.ai.descent_ai import DescentAI
from app.ai.heuristic_ai import HeuristicAI
from app.ai.heuristic_weights import HEURISTIC_WEIGHT_PROFILES
from app.config.thresholds import WIN_RATE_BEAT_BEST
from app.models import AIConfig
from app.training.checked_games import add_option, refuse_own_games
from app.training.config import TrainConfig, get_model_version_for_board
from app.training.generate_data import generate_dataset, generate_dataset_gpu_parallel
from app.training.selfplay_config import CURRICULUM_STAGES, CurriculumStage
from app.training.tournament import Tournament
from app.training.train import train_model


def get_diverse_opponent(
    player_num: int,
    seed: int,
    model_path: str | None = None,
) -> DescentAI | HeuristicAI:
    """Select opponent with diversity for training data quality.

    Mix: 50% heuristic (strong baseline), 30% descent (tree search), 20% weak heuristic.
    This diversity prevents the vicious cycle of weak-vs-weak selfplay.

    Args:
        player_num: Player number (1 or 2)
        seed: Random seed for reproducibility
        model_path: Path to neural net model for NN-based opponents (not yet used)

    Returns:
        Selected AI opponent
    """
    rng = py_random.Random(seed + player_num * 1000)
    roll = rng.random()

    if roll < 0.5:
        # 50% strong heuristic (difficulty 7-8) - provides strong baseline
        difficulty = rng.choice([7, 8])
        return HeuristicAI(
            player_num,
            AIConfig(
                difficulty=difficulty,
                think_time=1000,
                randomness=0.05,
                rngSeed=seed + player_num,
            ),
        )
    elif roll < 0.8:
        # 30% descent AI (tree search) - tactical depth
        return DescentAI(
            player_num,
            AIConfig(
                difficulty=6,
                think_time=500,
                randomness=0.1,
                rngSeed=seed + player_num,
            ),
        )
    else:
        # 20% weak heuristic (difficulty 3-4) - builds confidence, finds basic patterns
        difficulty = rng.choice([3, 4])
        return HeuristicAI(
            player_num,
            AIConfig(
                difficulty=difficulty,
                think_time=300,
                randomness=0.15,
                rngSeed=seed + player_num,
            ),
        )


def get_curriculum_stage(total_games: int, total_iterations: int) -> CurriculumStage:
    """Get curriculum stage based on training progress.

    Progresses through curriculum stages to build from exploration to strong play:
    - Early: High exploration, random/weak opponents
    - Mid: Moderate strength, tactical learning
    - Late: Strong play, quality trajectories

    Args:
        total_games: Total games played so far
        total_iterations: Number of iterations completed

    Returns:
        CurriculumStage for current training phase
    """
    # Progress based on cumulative games played
    if total_games < 200:
        return CURRICULUM_STAGES["explore_weak"]
    elif total_games < 1000:
        return CURRICULUM_STAGES["moderate_mcts"]
    elif total_games < 3000:
        return CURRICULUM_STAGES["moderate_nnue"]
    elif total_games < 10000:
        return CURRICULUM_STAGES["strong_gumbel"]
    else:
        return CURRICULUM_STAGES["strong_full"]


# Optional integration with OptimizedTrainingPipeline (December 2025)
# Provides: export caching, curriculum feedback, health monitoring, distributed locks
try:
    from app.training.optimized_pipeline import get_optimized_pipeline
    HAS_OPTIMIZED_PIPELINE = True
except ImportError:
    HAS_OPTIMIZED_PIPELINE = False
    get_optimized_pipeline = None


def _atomic_copy_model(src: str, dst: str) -> None:
    """Atomically copy a model checkpoint, safely no-oping if src and dst are the same file."""
    if os.path.abspath(src) == os.path.abspath(dst):
        return
    dst = os.path.realpath(dst)  # write through a symlinked best model, as shutil.copy did
    dst_dir = os.path.dirname(dst)
    if dst_dir:
        os.makedirs(dst_dir, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=dst_dir or ".",
            prefix=".model_promote_",
            suffix=".tmp",
            delete=False,
        ) as f:
            tmp_path = f.name
        shutil.copy2(src, tmp_path)
        os.replace(tmp_path, dst)
    finally:
        if tmp_path is not None and os.path.exists(tmp_path):
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)


def export_heuristic_profiles(log_dir: str) -> None:
    """
    Export the current heuristic weight profiles to a JSON file in the
    configured training log directory. This keeps heuristic tuning as an
    offline concern without changing runtime defaults.
    """
    try:
        base_dir = os.getcwd()
        target_dir = os.path.join(base_dir, log_dir)
        os.makedirs(target_dir, exist_ok=True)
        out_path = os.path.join(
            target_dir,
            "heuristic_profiles.v1.json",
        )
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=target_dir,
                prefix=".heuristic_profiles_",
                suffix=".tmp",
                delete=False,
            ) as f:
                tmp_path = f.name
                json.dump(HEURISTIC_WEIGHT_PROFILES, f, indent=2, sort_keys=True)
            os.replace(tmp_path, out_path)
        finally:
            if tmp_path is not None and os.path.exists(tmp_path):
                with contextlib.suppress(OSError):
                    os.unlink(tmp_path)
    except Exception as exc:  # noqa: BLE001
        print("Warning: failed to export heuristic profiles:", str(exc))


def run_training_loop(
    config: TrainConfig | None = None, use_optimized_pipeline: bool = True, allow_unchecked_games: bool = False,
):
    """Run the training loop with self-play, training, and evaluation.

    Args:
        config: Training configuration. If None, uses defaults.
        use_optimized_pipeline: If True and available, uses OptimizedTrainingPipeline
            for enhanced features (export caching, health monitoring, distributed locks).
        allow_unchecked_games: Needed, as the games aren't checked. Only a person should decide that.
    """
    refuse_own_games(allow_unchecked_games)
    if config is None:
        config = TrainConfig()

    # Use optimized pipeline if available and requested
    if use_optimized_pipeline and HAS_OPTIMIZED_PIPELINE:
        return _run_training_loop_optimized(config, allow_unchecked_games)

    num_players = getattr(config, "num_players", 2)
    print(
        f"Starting training loop: {config.iterations} iterations, "
        f"{config.episodes_per_iter} games/iter"
    )

    # Use absolute paths
    base_dir = os.getcwd()
    data_file = os.path.join(
        base_dir,
        config.data_dir,
        "self_play_data.npz",
    )
    model_file = os.path.join(
        base_dir,
        config.model_dir,
        f"{config.model_id}.pth",
    )
    best_model_file = os.path.join(
        base_dir,
        config.model_dir,
        f"{config.model_id}_best.pth",
    )

    # Initialize best model if not exists
    if not os.path.exists(best_model_file) and os.path.exists(model_file):
        _atomic_copy_model(model_file, best_model_file)

    # Use the configured number of training iterations so callers can control
    # how many self-play / training / evaluation cycles are run.
    num_loops = config.iterations
    total_games = 0  # Track cumulative games for curriculum progression

    for i in range(num_loops):
        # Get curriculum stage for current training progress
        stage = get_curriculum_stage(total_games, i)
        print(f"\n=== Iteration {i+1}/{num_loops} ===")
        print(f"Curriculum stage: {stage.name} (games: {total_games}, temp: {stage.temperature})")

        # 1. Self-Play Data Generation
        # Choose between GPU parallel (fast, heuristic-based) or CPU sequential
        # (slower but uses tree search via DescentAI for higher quality)
        if config.use_gpu_parallel_datagen:
            print("Generating self-play data (GPU parallel mode)...")
            generate_dataset_gpu_parallel(
                num_games=config.episodes_per_iter,
                output_file=data_file,
                board_type=config.board_type,
                seed=config.seed + i,  # Vary seed per iteration
                max_moves=config.max_moves_per_game,
                num_players=num_players,
                history_length=config.history_length,
                feature_version=config.feature_version,
                gpu_batch_size=config.gpu_batch_size,
            )
        else:
            print("Generating self-play data (CPU sequential mode with diverse opponents)...")

            # Use diverse opponents to prevent weak-vs-weak selfplay trap
            # Mix: 50% strong heuristic, 30% descent, 20% weak heuristic
            ai1 = get_diverse_opponent(
                player_num=1,
                seed=config.seed + i * 100,  # Vary by iteration for diversity
                model_path=model_file if os.path.exists(model_file) else None,
            )
            ai2 = get_diverse_opponent(
                player_num=2,
                seed=config.seed + i * 100 + 1,  # Different seed from player 1
                model_path=model_file if os.path.exists(model_file) else None,
            )
            print(f"  Player 1: {type(ai1).__name__}, Player 2: {type(ai2).__name__}")

            # Generate data
            generate_dataset(
                num_games=config.episodes_per_iter,
                output_file=data_file,
                ai1=ai1,
                ai2=ai2,
                board_type=config.board_type,
                seed=config.seed + i,
                history_length=config.history_length,
                feature_version=config.feature_version,
            )

        # Update total games for curriculum tracking
        total_games += config.episodes_per_iter

        # 2. Train Neural Net
        print("Training neural network...")
        # Train on current data, saving to candidate model file
        candidate_model_file = os.path.join(
            base_dir,
            config.model_dir,
            f"{config.model_id}_candidate.pth",
        )
        # Board-aware model version (centralized in config.py)
        model_version = get_model_version_for_board(config.board_type)

        # Create checkpoint directory for this iteration
        checkpoint_dir = os.path.join(base_dir, config.log_dir, "checkpoints")
        os.makedirs(checkpoint_dir, exist_ok=True)

        # train_model now extracts warmup/scheduler/stopping params from config
        # Enable safety features for production training loops
        train_model(
            config=config,
            data_path=data_file,
            save_path=candidate_model_file,
            model_version=model_version,
            checkpoint_dir=checkpoint_dir,
            checkpoint_interval=max(1, config.epochs_per_iter // 5),  # ~5 checkpoints per iter
            enable_circuit_breaker=True,
            enable_anomaly_detection=True,
            enable_graceful_shutdown=True,
            allow_unchecked_games=allow_unchecked_games,
        )

        # 3. Evaluation (Tournament)
        if os.path.exists(best_model_file):
            print("Running tournament: Candidate vs Best...")
            tournament = Tournament(
                candidate_model_file,
                best_model_file,
                num_games=50,  # Increased from 10 for statistical validity
                board_type=config.board_type,
                num_players=num_players,
            )
            results = tournament.run()

            # Promotion logic: Candidate must win > 55% of games
            # (excluding draws)
            total_decisive = results["A"] + results["B"]
            if total_decisive > 0:
                win_rate = results["A"] / total_decisive
                print(f"Candidate win rate: {win_rate:.2f}")

                if win_rate > WIN_RATE_BEAT_BEST:
                    print("Candidate promoted to Best Model!")
                    _atomic_copy_model(candidate_model_file, best_model_file)
                    # Also update the main model file used for inference
                    _atomic_copy_model(candidate_model_file, model_file)
                else:
                    print("Candidate failed to beat Best Model.")
            else:
                print(
                    "Tournament inconclusive (all draws). Keeping Best Model."
                )
        else:
            # First iteration, promote candidate immediately
            print("First model generated. Promoting to Best Model.")
            _atomic_copy_model(candidate_model_file, best_model_file)
            _atomic_copy_model(candidate_model_file, model_file)

        # Export the current heuristic weight profiles after each iteration so
        # that offline tools can inspect/tune them without changing runtime
        # defaults.
        export_heuristic_profiles(config.log_dir)

        print("Iteration complete.")


def _run_training_loop_optimized(config: TrainConfig, allow_unchecked_games: bool) -> None:
    """Run training loop using OptimizedTrainingPipeline.

    This version provides:
    - Export caching (skip unchanged data)
    - Distributed locks (prevent concurrent training)
    - Health monitoring (track status and alerts)
    - Curriculum feedback (adaptive weights)
    - Model registry (full traceability)
    """
    pipeline = get_optimized_pipeline()

    # Determine config key from board type
    board_type = config.board_type.value if hasattr(config.board_type, 'value') else str(config.board_type)
    num_players = getattr(config, 'num_players', 2)
    config_key = f"{board_type}_{num_players}p"

    print(
        f"Starting optimized training loop for {config_key}: "
        f"{config.iterations} iterations, {config.episodes_per_iter} games/iter"
    )
    print(f"  Pipeline status: {pipeline.get_status().available_features}")

    base_dir = os.getcwd()
    model_file = os.path.join(
        base_dir,
        config.model_dir,
        f"{config.model_id}.pth",
    )
    best_model_file = os.path.join(
        base_dir,
        config.model_dir,
        f"{config.model_id}_best.pth",
    )

    # Initialize best model if not exists
    if not os.path.exists(best_model_file) and os.path.exists(model_file):
        _atomic_copy_model(model_file, best_model_file)

    num_loops = config.iterations

    for i in range(num_loops):
        print(f"\n=== Iteration {i+1}/{num_loops} ===")

        # Check if training should run (using pipeline signals)
        should_train, reason = pipeline.should_train(config_key)
        if not should_train:
            print(f"Skipping training: {reason}")
            continue

        # Get curriculum weight for adaptive training (guard NaN/Inf/non-positive)
        raw_weight = pipeline.get_curriculum_weight(config_key)
        curriculum_weight = (
            float(raw_weight)
            if isinstance(raw_weight, (int, float))
            and not isinstance(raw_weight, bool)
            and math.isfinite(raw_weight)
            and raw_weight > 0
            else 1.0
        )
        effective_games = max(1, int(config.episodes_per_iter * curriculum_weight))
        print(f"Curriculum weight: {curriculum_weight:.2f} -> {effective_games} games")

        # 1. Self-Play Data Generation (same as before)
        data_file = os.path.join(base_dir, config.data_dir, "self_play_data.npz")

        if config.use_gpu_parallel_datagen:
            print("Generating self-play data (GPU parallel mode)...")
            generate_dataset_gpu_parallel(
                num_games=effective_games,
                output_file=data_file,
                board_type=config.board_type,
                seed=config.seed + i,
                max_moves=config.max_moves_per_game,
                num_players=num_players,
                history_length=config.history_length,
                feature_version=config.feature_version,
                gpu_batch_size=config.gpu_batch_size,
            )
        else:
            print("Generating self-play data (CPU sequential mode with diverse opponents)...")
            # Use diverse opponents to prevent weak-vs-weak selfplay trap
            ai1 = get_diverse_opponent(
                player_num=1,
                seed=config.seed + i * 100,
                model_path=model_file if os.path.exists(model_file) else None,
            )
            ai2 = get_diverse_opponent(
                player_num=2,
                seed=config.seed + i * 100 + 1,
                model_path=model_file if os.path.exists(model_file) else None,
            )
            print(f"  Player 1: {type(ai1).__name__}, Player 2: {type(ai2).__name__}")
            generate_dataset(
                num_games=effective_games,
                output_file=data_file,
                ai1=ai1,
                ai2=ai2,
                board_type=config.board_type,
                seed=config.seed + i,
                history_length=config.history_length,
                feature_version=config.feature_version,
            )

        # 2. Training via OptimizedPipeline
        print("Training via optimized pipeline...")
        result = pipeline.run_training(
            config_key=config_key,
            npz_path=data_file,
            skip_export=True,  # Data already in NPZ format
            allow_unchecked_games=allow_unchecked_games,
        )

        if result.success:
            print(f"Training complete: {result.message}")
            if result.model_path and os.path.exists(result.model_path):
                # 3. Evaluation Tournament
                if os.path.exists(best_model_file):
                    print("Running tournament: Candidate vs Best...")
                    tournament = Tournament(
                        result.model_path,
                        best_model_file,
                        num_games=50,  # Increased from 10 for statistical validity
                        board_type=config.board_type,
                        num_players=num_players,
                    )
                    results = tournament.run()

                    total_decisive = results["A"] + results["B"]
                    if total_decisive > 0:
                        win_rate = results["A"] / total_decisive
                        print(f"Candidate win rate: {win_rate:.2f}")

                        if win_rate > WIN_RATE_BEAT_BEST:
                            print("Candidate promoted to Best Model!")
                            _atomic_copy_model(result.model_path, best_model_file)
                            _atomic_copy_model(result.model_path, model_file)
                        else:
                            print("Candidate failed to beat Best Model.")
                    else:
                        print("Tournament inconclusive (all draws). Keeping Best Model.")
                else:
                    print("First model generated. Promoting to Best Model.")
                    _atomic_copy_model(result.model_path, best_model_file)
                    _atomic_copy_model(result.model_path, model_file)
        else:
            print(f"Training failed: {result.message}")

        export_heuristic_profiles(config.log_dir)
        print("Iteration complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the training loop with the default configuration")
    add_option(parser)
    run_training_loop(allow_unchecked_games=parser.parse_args().allow_unchecked_games)
