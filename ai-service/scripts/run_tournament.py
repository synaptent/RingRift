#!/usr/bin/env python3
"""Unified Tournament Runner for RingRift AI Evaluation.

This script consolidates all tournament functionality into a single entry point
with multiple modes, each preserving the unique features of the original scripts:

Modes:
  basic        - Simple AI vs AI tournament
  models       - Neural network model evaluation (run_model_elo_tournament.py)
  distributed  - Multi-tier difficulty ladder (run_distributed_tournament.py)
  ssh          - SSH-distributed tournament [DEPRECATED - use distributed mode]
  eval         - Evaluation pool tournament (run_eval_tournaments.py)
  diverse      - All board/player configs (run_diverse_tournaments.py)
  weights      - Heuristic weight profiles [ARCHIVED]
  crossboard   - Cross-board analysis [ARCHIVED]

Deprecated standalone scripts removed from the repo (archived under scripts/archive/deprecated):
  - run_ai_tournament.py (basic mode is handled here)
  - run_axis_aligned_tournament.py (weights mode archived)
  - run_crossboard_difficulty_tournament.py (crossboard mode archived)

Note: run_ssh_distributed_tournament.py is kept in scripts/ as it's used by p2p_orchestrator.

Usage:
    # Basic tournament
    python run_tournament.py basic --p1 heuristic --p2 mcts --games 100

    # Model evaluation
    python run_tournament.py models --board square8 --players 2 --continuous

    # Distributed ladder
    python run_tournament.py distributed --tiers D1-D5 --workers 4

    # All configs
    python run_tournament.py diverse --orchestrator local

Configuration is loaded from config/unified_loop.yaml for consistent settings.
Results are persisted to the unified Elo database (data/unified_elo.db).
"""

from __future__ import annotations

import argparse
import os
import logging
import sys
from pathlib import Path
from typing import Any

# Setup path
AI_SERVICE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AI_SERVICE_ROOT))

from app.config.unified_config import get_config
from app.rules.standard_rules import RULES_CHOICES, RULES_HELP
from app.tournament.config import TournamentConfig

logger = logging.getLogger(__name__)

# The ladder programs have their own name for the large hexagonal board
LADDER_BOARDS = {"hexagonal": "hex"}


def setup_logging(verbose: bool = False):
    """Configure logging for tournament execution."""
    from scripts.lib.logging_config import setup_script_logging
    global logger
    logger = setup_script_logging("run_tournament")
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)


def create_parser() -> argparse.ArgumentParser:
    """Create the argument parser with all modes."""
    parser = argparse.ArgumentParser(
        description="Unified Tournament Runner for RingRift AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # Global options
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--config", type=str, help="Config file path (default: config/unified_loop.yaml)")
    parser.add_argument("--output-dir", type=str, default="tournament_results", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    # Create subparsers for each mode
    subparsers = parser.add_subparsers(dest="mode", help="Tournament mode")

    # Basic mode (consolidated)
    basic = subparsers.add_parser("basic", help="Basic AI vs AI tournament")
    basic.add_argument("--p1", type=str, default="heuristic", help="Player 1 AI type")
    basic.add_argument("--p1-diff", type=int, default=5, help="Player 1 difficulty")
    basic.add_argument("--p2", type=str, default="mcts", help="Player 2 AI type")
    basic.add_argument("--p2-diff", type=int, default=5, help="Player 2 difficulty")
    basic.add_argument("--board", type=str, default="square8", help="Board type")
    basic.add_argument("--games", type=int, default=100, help="Number of games")
    basic.add_argument("--max-moves", type=int, default=10000, help="Max moves per game")
    basic.add_argument(
        "--export-jsonl",
        action="store_true",
        help="Legacy games.jsonl output (archived; DB recording only)",
    )

    # Models mode (from run_model_elo_tournament.py)
    models = subparsers.add_parser("models", help="Neural network model evaluation")
    models.add_argument("--board", type=str, default="square8", help="Board type")
    models.add_argument("--players", type=int, default=2, help="Number of players")
    models.add_argument("--games", type=int, help="Games per matchup (default from config)")
    models.add_argument("--include-baselines", action="store_true", help="Include baseline AIs")
    models.add_argument("--continuous", action="store_true", help="Run continuously")
    models.add_argument("--interval", type=int, default=3600, help="Continuous interval (seconds)")
    models.add_argument("--all-configs", action="store_true", help="Run all board/player configs")
    models.add_argument("--elo-matchmaking", action="store_true", help="Match by Elo rating")

    # Distributed mode (from run_distributed_tournament.py)
    distributed = subparsers.add_parser("distributed", help="Multi-tier difficulty ladder")
    distributed.add_argument("--board", type=str, default="square8", help="Board type")
    distributed.add_argument("--players", type=int, default=2, help="Number of players")
    distributed.add_argument("--tiers", type=str, default="D1-D10", help="Tiers to include (e.g., D1-D5 or D1,D3,D5)")
    distributed.add_argument("--games", type=int, default=50, help="Games per matchup")
    distributed.add_argument("--workers", type=int, default=4, help="Parallel workers")
    distributed.add_argument("--resume", type=str, help="Resume from checkpoint")

    # SSH mode (from run_ssh_distributed_tournament.py)
    ssh = subparsers.add_parser("ssh", help="SSH-distributed tournament")
    ssh.add_argument("--board", type=str, default="square8", help="Board type")
    ssh.add_argument("--players", type=int, choices=[2], default=2, help="Number of players")
    ssh.add_argument("--tiers", type=str, default="D1-D10", help="Tiers to include")
    ssh.add_argument("--games", type=int, default=50, help="Games per matchup")
    ssh.add_argument("--hosts", type=str, help="Hosts config file")

    # Eval mode (from run_eval_tournaments.py)
    eval_parser = subparsers.add_parser("eval", help="Evaluation pool tournament")
    eval_parser.add_argument("--pool", type=str, required=True, help="Evaluation pool name")
    eval_parser.add_argument(
        "--ai-specs", type=str, nargs="+", required=True, metavar="SPEC",
        help="The player, and optionally its opponent: a level (D4) or random, heuristic, minimax, mcts, descent",
    )
    eval_parser.add_argument("--games", type=int, default=20, help="Games per scenario")
    eval_parser.add_argument("--demo", action="store_true", help="Demo mode (fewer games)")

    # Diverse mode (from run_diverse_tournaments.py)
    diverse = subparsers.add_parser("diverse", help="All board/player configurations")
    diverse.add_argument("--orchestrator", type=str, choices=["local", "distributed"], default="local")
    diverse.add_argument("--games", type=int, default=50, help="Games per configuration")
    diverse.add_argument("--rules", choices=RULES_CHOICES, default="classic", help=RULES_HELP)
    diverse.add_argument("--continuous", action="store_true", help="Run continuously")
    diverse.add_argument("--interval", type=int, default=3600, help="Interval between runs (seconds)")

    # Weights mode (archived)
    weights = subparsers.add_parser("weights", help="Heuristic weight profile tournament (archived)")
    weights.add_argument("--board", type=str, default="square8", help="Board type")
    weights.add_argument(
        "--boards",
        type=str,
        default=None,
        help="Comma-separated boards (legacy axis-aligned compatibility)",
    )
    weights.add_argument("--profiles-dir", type=str, required=True, help="Profiles directory")
    weights.add_argument("--games", type=int, default=20, help="Games per matchup")
    weights.add_argument(
        "--games-per-pair",
        type=int,
        dest="games_per_pair",
        default=None,
        help="Legacy alias for games per matchup",
    )
    weights.add_argument("--max-moves", type=int, default=None, help="Max moves per game")
    weights.add_argument(
        "--seed",
        type=int,
        dest="weights_seed",
        default=None,
        help="Seed override for weights mode",
    )
    weights.add_argument(
        "--output",
        type=str,
        dest="weights_output",
        default=None,
        help="Explicit output path for the JSON summary",
    )
    weights.add_argument("--include-baselines", action="store_true", help="Include baseline AIs")
    weights.add_argument(
        "--include-baseline",
        action="store_true",
        dest="include_baseline",
        help="Legacy alias for including baseline AIs",
    )

    # Crossboard mode (archived)
    crossboard = subparsers.add_parser("crossboard", help="Cross-board difficulty analysis (archived)")
    crossboard.add_argument("--boards", type=str, default="square8,square19,hexagonal", help="Boards to compare")
    crossboard.add_argument("--players", type=int, default=2, help="Number of players")
    crossboard.add_argument("--tiers", type=str, default="D1-D10", help="Tiers to include")
    crossboard.add_argument("--games", type=int, default=30, help="Games per matchup")
    crossboard.add_argument(
        "--games-per-matchup",
        type=int,
        dest="games_per_matchup",
        default=None,
        help="Legacy alias for games per matchup",
    )
    crossboard.add_argument("--workers", type=int, default=None, help="Parallel workers per board")
    crossboard.add_argument(
        "--seed",
        type=int,
        dest="crossboard_seed",
        default=None,
        help="Seed override for crossboard mode",
    )
    crossboard.add_argument(
        "--think-time-scale",
        type=float,
        dest="think_time_scale",
        default=None,
        help="Multiply tier think_time_ms by this factor",
    )
    crossboard.add_argument(
        "--max-moves",
        type=int,
        default=None,
        help="Max moves per game before declaring draw",
    )
    crossboard.add_argument(
        "--wilson-confidence",
        type=float,
        dest="wilson_confidence",
        default=None,
        help="Wilson CI confidence for decisive matchups",
    )
    crossboard.add_argument(
        "--nn-model-id",
        type=str,
        dest="nn_model_id",
        default=None,
        help="Override CNN model id used by ladder tiers",
    )
    crossboard.add_argument(
        "--output-json",
        type=str,
        dest="output_json",
        default=None,
        help="Explicit output path for combined JSON report",
    )
    crossboard.add_argument(
        "--board-report",
        action="append",
        dest="board_report",
        default=[],
        help="Aggregate existing per-board reports (format: board=path)",
    )
    crossboard.add_argument("--demo", action="store_true", help="Demo mode")

    return parser


def run_basic_tournament(args: argparse.Namespace, config: Any) -> int:
    """Run basic AI vs AI tournament."""
    from app.db.unified_recording import RecordSource
    from app.tournament import AIAgent, AIAgentRegistry, TournamentRunner
    from app.tournament.recording import TournamentRecordingOptions
    from app.tournament.scheduler import RoundRobinScheduler
    from scripts.lib.cli import parse_board_type

    def agent_type_from_name(name: str):
        from app.tournament import AgentType

        key = name.strip().lower()
        if key == "random":
            return AgentType.RANDOM
        if key == "heuristic":
            return AgentType.HEURISTIC
        if key == "minimax":
            return AgentType.MINIMAX
        if key == "mcts":
            return AgentType.MCTS
        if key == "descent":
            return AgentType.DESCENT
        return AgentType.HEURISTIC

    if args.export_jsonl:
        logger.warning("Legacy JSONL export is archived; defaulting to DB recording.")

    board_type = parse_board_type(args.board)
    p1_id = f"{args.p1.lower()}_d{args.p1_diff}"
    p2_id = f"{args.p2.lower()}_d{args.p2_diff}"

    registry = AIAgentRegistry()
    registry.register(AIAgent(
        agent_id=p1_id,
        name=p1_id,
        agent_type=agent_type_from_name(args.p1),
        search_depth=max(1, int(args.p1_diff)),
        metadata={"difficulty": int(args.p1_diff)},
    ))
    registry.register(AIAgent(
        agent_id=p2_id,
        name=p2_id,
        agent_type=agent_type_from_name(args.p2),
        search_depth=max(1, int(args.p2_diff)),
        metadata={"difficulty": int(args.p2_diff)},
    ))

    recording_options = TournamentRecordingOptions(
        enabled=True,
        source=RecordSource.TOURNAMENT,
        engine_mode="ai_vs_ai",
        db_prefix="tournament",
        db_dir="data/games",
        tags=[
            "ai_vs_ai",
            "run_tournament",
            f"board_{board_type.value}",
            "players_2",
        ],
        extra_metadata={
            "p1_ai": args.p1,
            "p1_difficulty": args.p1_diff,
            "p2_ai": args.p2,
            "p2_difficulty": args.p2_diff,
            "source": "run_tournament.py",
        },
    )

    scheduler = RoundRobinScheduler(
        games_per_pairing=args.games,
        shuffle_order=False,
    )
    runner = TournamentRunner(
        agent_registry=registry,
        scheduler=scheduler,
        max_workers=1,
        max_moves=args.max_moves,
        seed=args.seed,
        persist_to_unified_elo=False,
        recording_options=recording_options,
    )

    results = runner.run_tournament(
        agent_ids=[p1_id, p2_id],
        board_type=board_type,
        num_players=2,
        games_per_pairing=args.games,
    )
    results.compute_stats()

    p1_stats = results.agent_stats.get(p1_id, {})
    p2_stats = results.agent_stats.get(p2_id, {})

    print("\n" + "=" * 40)
    print("Final Results:")
    print(f"  {args.p1} (P1): {p1_stats.get('wins', 0)} wins")
    print(f"  {args.p2} (P2): {p2_stats.get('wins', 0)} wins")
    print(f"  Draws: {p1_stats.get('draws', 0)}")
    print("=" * 40)
    return 0


def run_models_tournament(args: argparse.Namespace, config: Any) -> int:
    """Run neural network model evaluation."""
    # Delegate to original script logic
    from scripts.run_model_elo_tournament import main as model_tournament_main

    # Convert args to original format
    sys_argv = [
        "run_model_elo_tournament.py",
        "--board", args.board,
        "--players", str(args.players),
        "--run",  # Without it the program only lists the matchups
        "--include-baselines" if args.include_baselines else "--no-baselines",
    ]
    if args.games:
        sys_argv.extend(["--games", str(args.games)])
    if args.continuous:
        sys_argv.append("--continuous")
        sys_argv.extend(["--continuous-interval", str(args.interval)])
    if args.all_configs:
        sys_argv.append("--all-configs")
    if args.elo_matchmaking:
        sys_argv.append("--elo-matchmaking")

    sys.argv = sys_argv
    return model_tournament_main()


def run_distributed_tournament(args: argparse.Namespace, config: Any) -> int:
    """Run distributed difficulty ladder tournament."""
    from scripts.run_distributed_tournament import main as distributed_main
    from scripts.run_ssh_distributed_tournament import parse_tiers_spec

    sys_argv = [
        "run_distributed_tournament.py",
        "--board", LADDER_BOARDS.get(args.board, args.board),
        "--num-players", str(args.players),
        "--tiers", ",".join(parse_tiers_spec(args.tiers)),
        "--games-per-matchup", str(args.games),
        "--workers", str(args.workers),
        "--output-dir", args.output_dir,
        "--seed", str(args.seed),
    ]
    if args.resume:
        sys_argv.extend(["--resume", args.resume])

    sys.argv = sys_argv
    return distributed_main()


def run_ssh_tournament(args: argparse.Namespace, config: Any) -> int:
    """Run SSH-distributed tournament."""
    from scripts.run_ssh_distributed_tournament import main as ssh_main

    sys_argv = [
        "run_ssh_distributed_tournament.py",
        "--board", LADDER_BOARDS.get(args.board, args.board),
        "--tiers", args.tiers,
        "--games-per-matchup", str(args.games),
        "--output-dir", args.output_dir,
        "--seed", str(args.seed),
    ]
    if args.hosts:
        sys_argv.extend(["--config", args.hosts])

    sys.argv = sys_argv
    return ssh_main()


def run_eval_tournament(args: argparse.Namespace, config: Any) -> int:
    """Run evaluation pool tournament."""
    from scripts.run_eval_tournaments import main as eval_main

    player, *opponent = args.ai_specs
    if len(opponent) > 1:
        logger.error("--ai-specs takes a player and at most one opponent")
        return 2
    sys_argv = [
        "run_eval_tournaments.py",
        "--pool", args.pool,
        "--tier" if player[1:].isdigit() else "--engine", player,
        "--num-games", str(args.games),
        "--run-dir", args.output_dir,
        "--seed", str(args.seed),
    ]
    if opponent:
        sys_argv.extend(["--opponent", *opponent])
    if args.demo:
        sys_argv.append("--demo")

    sys.argv = sys_argv
    return eval_main()


def run_diverse_tournament(args: argparse.Namespace, config: Any) -> int:
    """Run all board/player configuration tournaments."""
    from scripts.run_diverse_tournaments import main as diverse_main

    sys_argv = [
        "run_diverse_tournaments.py",
        "--games-per-config", str(args.games),
        "--rules", args.rules,
    ]
    if args.orchestrator == "distributed":
        sys_argv.append("--distributed")
    if args.continuous:
        sys_argv.extend(["--interval-hours", str(args.interval / 3600)])

    sys.argv = sys_argv
    return diverse_main()


def run_weights_tournament(args: argparse.Namespace, config: Any) -> int:
    """Run heuristic weight profile tournament."""
    print("Weights mode is archived. Use scripts/archive/deprecated/run_axis_aligned_tournament.py if needed.")
    return 2


def run_crossboard_tournament(args: argparse.Namespace, config: Any) -> int:
    """Run cross-board difficulty analysis."""
    print("Crossboard mode is archived. Use scripts/archive/deprecated/run_crossboard_difficulty_tournament.py if needed.")
    return 2


# Mode dispatch table
MODE_HANDLERS = {
    "basic": run_basic_tournament,
    "models": run_models_tournament,
    "distributed": run_distributed_tournament,
    "ssh": run_ssh_tournament,
    "eval": run_eval_tournament,
    "diverse": run_diverse_tournament,
    "weights": run_weights_tournament,
    "crossboard": run_crossboard_tournament,
}


def main() -> int:
    """Main entry point."""
    parser = create_parser()
    args = parser.parse_args()

    if not args.mode:
        parser.print_help()
        print("\nError: Please specify a tournament mode.")
        return 1

    setup_logging(args.verbose)
    os.environ["RINGRIFT_TOURNAMENT_ENTRYPOINT"] = "run_tournament"

    # Load config
    config_path = args.config or str(AI_SERVICE_ROOT / "config" / "unified_loop.yaml")
    config = get_config(config_path)
    tournament_config = TournamentConfig.from_args(args, config, config_path)

    # Apply config defaults
    if hasattr(args, "games") and args.games is None:
        args.games = tournament_config.games_per_matchup

    logger.info(f"Starting tournament mode: {args.mode}")
    logger.info(f"Output directory: {args.output_dir}")
    logger.info("Tournament config: %s", tournament_config.summary())

    # Create output directory
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    # Dispatch to mode handler
    handler = MODE_HANDLERS.get(args.mode)
    if handler:
        try:
            return handler(args, config)
        except ImportError as e:
            logger.error(f"Failed to import tournament module: {e}")
            logger.error("Make sure the original script exists and has a main() function.")
            return 1
        except Exception as e:
            logger.exception(f"Tournament failed: {e}")
            return 1
    else:
        logger.error(f"Unknown mode: {args.mode}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
