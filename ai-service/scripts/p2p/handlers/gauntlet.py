"""Gauntlet HTTP Handlers Mixin.

Provides HTTP endpoints for distributed gauntlet evaluation.
Enables parallel model evaluation across cluster nodes by distributing
game batches to worker nodes and aggregating results.

Usage:
    class P2POrchestrator(GauntletHandlersMixin, ...):
        pass

Endpoints:
    POST /gauntlet/execute - Execute a batch of gauntlet games (worker)
    POST /gauntlet/start - Start distributed gauntlet run (leader only)
    GET /gauntlet/status - Get gauntlet run status and progress
    GET /gauntlet/results - Get completed gauntlet results

Gauntlet Workflow:
    1. Leader starts gauntlet via /gauntlet/start with model and opponents
    2. Leader distributes game batches to workers via /gauntlet/execute
    3. Workers play games and return results
    4. Leader aggregates results and determines win rates
    5. Results used for model promotion decisions (vs RANDOM: 85%, vs HEURISTIC: 60%)
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiohttp import web

from scripts.p2p.handlers.base import BaseP2PHandler
from scripts.p2p.handlers.timeout_decorator import handler_timeout, HANDLER_TIMEOUT_TOURNAMENT
# Dec 2025: Use consolidated handler utilities
from scripts.p2p.handlers.handlers_base import get_event_bridge
# Jan 2026: Use typed event emitter for proper EVALUATION_COMPLETED emission
from scripts.p2p.p2p_event_bridge import emit_p2p_gauntlet_completed

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# Event bridge manager for safe event emission (Dec 2025 consolidation)
_event_bridge = get_event_bridge()


def _failed_game(
    task_id: str, model_id: str, baseline_id: str, error: object, duration_sec: float = 0.0
) -> dict[str, Any]:
    """The answer for a game without a result. It isn't a draw."""
    return {
        "task_id": task_id,
        "model_id": model_id,
        "baseline_id": baseline_id,
        "model_won": False,
        "baseline_won": False,
        "draw": False,
        "game_length": 0,
        "duration_sec": duration_sec,
        "error": str(error) or repr(error),
    }


class GauntletHandlersMixin(BaseP2PHandler):
    """Mixin providing gauntlet HTTP handlers.

    Inherits from BaseP2PHandler for consistent response formatting.

    Requires the implementing class to have:
    - node_id: str
    - self_info: NodeInfo
    - ringrift_path: str
    """

    # Type hints for IDE support
    node_id: str
    ringrift_path: str

    @handler_timeout(HANDLER_TIMEOUT_TOURNAMENT)
    async def handle_gauntlet_execute(self, request: web.Request) -> web.Response:
        """POST /gauntlet/execute - Execute a batch of gauntlet games.

        Workers receive batches of games to play and return results.
        This endpoint allows distributed gauntlet evaluation across the cluster.

        Request body:
            {
                "run_id": "abc123",
                "config_key": "square8_2p",
                "tasks": [
                    {"task_id": "...", "model_id": "...", "baseline_id": "...", "game_num": 0},
                    ...
                ]
            }

        Response:
            {
                "success": true,
                "results": [
                    {"task_id": "...", "model_id": "...", "model_won": true, ...},
                    ...
                ]
            }
        """
        try:
            data = await request.json()
        except (AttributeError, ValueError, UnicodeDecodeError):
            # Dec 2025: Catch all JSON parsing errors
            return self.error_response("Invalid JSON", status=400)

        run_id = data.get("run_id", "unknown")
        config_key = data.get("config_key", "")
        tasks = data.get("tasks", [])

        if not config_key or not tasks:
            return self.error_response("config_key and tasks required", status=400)

        logger.info(f"Gauntlet: Executing {len(tasks)} games for {config_key} (run {run_id})")

        try:
            results = await self._execute_gauntlet_batch(config_key, tasks)

            return self.json_response({
                "success": True,
                "node_id": self.node_id,
                "run_id": run_id,
                "games_completed": len(results),
                "results": results,
            })

        except Exception as e:
            logger.info(f"Gauntlet execution error: {e}")
            return self.error_response(
                str(e),
                status=500,
                details={"success": False},
            )

    async def _execute_gauntlet_batch(
        self,
        config_key: str,
        tasks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Execute a batch of gauntlet games.

        Args:
            config_key: Config like "square8_2p"
            tasks: List of task dicts

        Returns:
            List of result dicts
        """
        results = []

        # Parse config
        parts = config_key.split("_")
        board_type = parts[0]
        num_players = int(parts[1].replace("p", ""))

        # Load model paths
        model_dir = Path(self.ringrift_path) / "ai-service" / "data" / "models"

        # Execute games concurrently in small batches
        batch_size = 4  # Run 4 games at a time
        for batch_start in range(0, len(tasks), batch_size):
            batch = tasks[batch_start:batch_start + batch_size]

            batch_coros = [
                self._execute_single_gauntlet_game(
                    task, board_type, num_players, model_dir
                )
                for task in batch
            ]

            batch_results = await asyncio.gather(*batch_coros, return_exceptions=True)

            for task, result in zip(batch, batch_results, strict=False):
                if isinstance(result, Exception):
                    results.append(
                        _failed_game(task["task_id"], task["model_id"], task["baseline_id"], result)
                    )
                else:
                    results.append(result)

            # Progress update
            logger.info(f"Gauntlet: Completed {len(results)}/{len(tasks)} games")

        return results

    async def _execute_single_gauntlet_game(
        self,
        task: dict[str, Any],
        board_type: str,
        num_players: int,
        model_dir: Path,
    ) -> dict[str, Any]:
        """Execute a single gauntlet game.

        Args:
            task: Task dict with model_id, baseline_id, etc.
            board_type: Board type (square8, etc.)
            num_players: Number of players
            model_dir: Path to model files

        Returns:
            Result dict
        """
        start_time = time.time()
        task_id = task["task_id"]
        model_id = task["model_id"]
        baseline_id = task["baseline_id"]

        try:
            # Run game in thread pool to avoid blocking
            # Dec 2025: Use get_running_loop() in async context
            loop = asyncio.get_running_loop()
            result = await loop.run_in_executor(
                None,
                self._run_gauntlet_game_sync,
                task_id, model_id, baseline_id,
                board_type, num_players, model_dir,
            )
            result["duration_sec"] = time.time() - start_time
            return result

        except Exception as e:
            return _failed_game(task_id, model_id, baseline_id, e, time.time() - start_time)

    def _run_gauntlet_game_sync(
        self,
        task_id: str,
        model_id: str,
        baseline_id: str,
        board_type: str,
        num_players: int,
        model_dir: Path,
    ) -> dict[str, Any]:
        """Synchronously run a single gauntlet game.

        This runs in a thread pool executor. Uses GameExecutor for consistent
        game execution across all gauntlet modes.
        """
        try:
            from app.execution.game_executor import GameExecutor
            from app.tournament.distributed_gauntlet import build_player_config

            # Model is player 1, baseline is player 2
            player_configs = [build_player_config(agent_id, model_dir) for agent_id in (model_id, baseline_id)]

            # Add random players for 3p/4p games
            while len(player_configs) < num_players:
                player_configs.append({"ai_type": "random", "difficulty": 1})

            # Run game using GameExecutor
            max_moves = 2000 if "19" in board_type else 500
            executor = GameExecutor(board_type=board_type, num_players=num_players)
            result = executor.run_game(
                player_configs=player_configs,
                max_moves=max_moves,
            )

            game_length = result.move_count

            if result.outcome.value == "error":
                return _failed_game(task_id, model_id, baseline_id, result.error_message or "the game failed")

            # GameExecutor uses 1-indexed winners. In 3p/4p an extra player can win:
            # then neither of the two did, and it isn't a draw either.
            draw = result.winner is None or result.outcome.value == "draw"
            return {
                "task_id": task_id,
                "model_id": model_id,
                "baseline_id": baseline_id,
                "model_won": not draw and result.winner == 1,
                "baseline_won": not draw and result.winner == 2,
                "draw": draw,
                "game_length": game_length,
                "duration_sec": 0.0,
            }

        except Exception as e:
            return _failed_game(task_id, model_id, baseline_id, e)

    @handler_timeout(HANDLER_TIMEOUT_TOURNAMENT)
    async def handle_gauntlet_status(self, request: web.Request) -> web.Response:
        """GET /gauntlet/status - Get current gauntlet execution status.

        Returns information about this node's gauntlet capabilities.
        """
        return self.json_response({
            "node_id": self.node_id,
            "available": True,
            "has_gpu": self.self_info.has_gpu if hasattr(self.self_info, "has_gpu") else False,
            "gpu_name": self.self_info.gpu_name if hasattr(self.self_info, "gpu_name") else "",
            "cpu_count": self.self_info.cpu_count if hasattr(self.self_info, "cpu_count") else 0,
        })

    @handler_timeout(HANDLER_TIMEOUT_TOURNAMENT)
    async def handle_gauntlet_quick_eval(self, request: web.Request) -> web.Response:
        """POST /gauntlet/quick-eval - Run quick gauntlet evaluation.

        This endpoint is called by GPU nodes to offload gauntlet work to
        CPU-rich nodes (like Vast instances). Returns win rate and pass status.
        """
        try:
            data = await request.json()
            config_key = data.get("config_key")
            model_id = data.get("model_id")
            baseline_id = data.get("baseline_id")
            games_per_side = data.get("games_per_side", 4)

            if not all([config_key, model_id, baseline_id]):
                return self.error_response("Missing required fields", status=400)

            # Parse config
            parts = config_key.rsplit("_", 1)
            if len(parts) != 2:
                return self.error_response("Invalid config_key", status=400)
            board_type = parts[0]
            num_players = int(parts[1].rstrip("p"))

            model_dir = Path(self.ringrift_path) / "ai-service" / "models"

            # Run games: model vs baseline from both sides
            wins = 0
            total_games = 0
            # Dec 2025: Use get_running_loop() in async context
            loop = asyncio.get_running_loop()

            for game_num in range(games_per_side * 2):
                model_first = game_num < games_per_side
                players = (model_id, baseline_id) if model_first else (baseline_id, model_id)
                result = await loop.run_in_executor(
                    None,
                    self._run_gauntlet_game_sync,
                    f"quick_eval_{game_num}", *players,
                    board_type, num_players, model_dir
                )
                if result.get("error"):
                    # Neither passed nor failed: no result may be announced
                    return self.error_response(f"Game {game_num} failed: {result['error']}", status=500)
                if result.get("model_won" if model_first else "baseline_won"):
                    wins += 1
                total_games += 1

            win_rate = wins / total_games if total_games > 0 else 0
            passed = win_rate >= 0.50

            # Jan 2026: Use typed emitter to properly emit EVALUATION_COMPLETED event
            # This ensures auto_promotion_daemon receives the event (it subscribes to EVALUATION_COMPLETED)
            await emit_p2p_gauntlet_completed(
                model_id=model_id,
                baseline_id=baseline_id,
                config_key=config_key,
                wins=wins,
                total_games=total_games,
                win_rate=win_rate,
                passed=passed,
                node_id=self.node_id,
            )

            return self.json_response({
                "success": True,
                "node_id": self.node_id,
                "model_id": model_id,
                "baseline_id": baseline_id,
                "wins": wins,
                "total_games": total_games,
                "win_rate": win_rate,
                "passed": passed,
            })

        except Exception as e:
            return self.error_response(str(e), status=500)
