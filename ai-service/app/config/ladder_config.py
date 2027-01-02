"""Canonical difficulty ladder configuration for RingRift.

This module defines a small, serialisable mapping from logical difficulty
levels (1–10) to concrete AI configurations for specific board types and
player counts. It is the single source of truth for the production
difficulty ladder used by:

* The FastAPI service (/ai/move) when constructing AIs for live games.
* Tier evaluation and gating scripts when calibrating candidate models.

The default mapping covers the square8 2-player ladder D1–D10 (D11 internal).
Additional boards or player counts can be added incrementally.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, replace
from typing import Literal

from app.models import AIType, BoardType
from app.utils.file_utils import atomic_write

logger = logging.getLogger(__name__)

LadderKey = tuple[int, BoardType, int]


@dataclass(frozen=True)
class LadderTierConfig:
    """Canonical assignment for a single difficulty tier.

    The (difficulty, board_type, num_players) triple identifies the tier.
    The remaining fields capture how that tier is realised in production.
    All fields are intentionally JSON-serialisable so that CI and offline
    tooling can persist and diff ladder assignments.
    """

    difficulty: int
    board_type: BoardType
    num_players: int
    ai_type: AIType
    model_id: str | None
    heuristic_profile_id: str | None
    randomness: float
    think_time_ms: int
    use_neural_net: bool = False
    # Descent whole-turn win search (AIConfig.turn_tactics).
    turn_tactics: bool = False
    # Value positions by app/ai/points_value.py or the ring race, without a network (AIConfig.race_scoring).
    race_scoring: bool = False
    # Gumbel tree search with network leaf values (AIConfig.gumbel_network_tree).
    gumbel_network_tree: bool = False
    # Whole-turn checks in front of the method (AIConfig.turn_guard).
    turn_guard: Literal["win", "full"] | None = None
    # Limit for a whole turn, in times think_time_ms (app/ai/turn_clock.py). None: each step has think_time_ms.
    # A vote of several networks (RINGRIFT_ENSEMBLE_ENABLED, levels 9 and 10) does not use it.
    # A request that names another ai_type keeps it, as it keeps the level's think time.
    turn_limit: float | None = None
    # Milliseconds a turn for the whole-turn player (app/ai/turn_race.py), which then plays this
    # tier instead of ``ai_type``. Where it can't, and when a request names an ai_type, the tier
    # plays as it does with None.
    whole_turn_ms: int | None = None
    # Its search (``TurnRaceAI``) and the file in models/ of the small network that judges games with
    # points for it. Without that file the tier plays as it does with ``whole_turn_ms`` None.
    whole_turn_style: str = "best_first"
    whole_turn_net: str | None = None
    # Instead of that search a bot program (``BOTS`` in app/ai/bot_program.py), which has at most whole_turn_ms,
    # or an easy player (``EASY`` in app/ai/easy_turn.py).
    whole_turn_bot: str | None = None
    # The share of the turns the whole-turn player takes; ``ai_type`` plays the others.
    whole_turn_share: float = 1.0
    notes: str = ""


def _build_default_square8_two_player_configs() -> dict[
    LadderKey, LadderTierConfig
]:
    """Return the built-in ladder assignments for square8 2-player tiers.

    These defaults mirror the canonical difficulty profiles in ``app.main``
    while threading through an explicit model / profile id so that
    calibration and promotion tooling can reason about assignments.

    Difficulty mapping:
    - D1: Random
    - D2: Heuristic (weaker profile)
    - D3: Heuristic (CMA-ES tuned)
    - D4: Minimax (neural/NNUE)
    - D5: Minimax (neural, higher budget)
    - D6: Descent (neural search)
    - D7: MCTS (heuristic-only)
    - D8: MCTS (neural)
    - D9-10: Gumbel MCTS (neural)

    Strength differences between tiers are expressed via ``ai_type``,
    ``use_neural_net``, ``randomness`` and ``think_time_ms``.
    """
    return {
        # D1 – random baseline on square8, 2-player.
        (1, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=1,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.RANDOM,
            model_id=None,
            heuristic_profile_id=None,
            randomness=0.5,
            think_time_ms=150,
            use_neural_net=False,
            notes=(
                "Random baseline tier used for entry-level difficulty and "
                "gating baselines."
            ),
        ),
        # D2 – easy heuristic baseline on square8, 2-player.
        (2, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=2,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.HEURISTIC,
            model_id="heuristic_v1_medium",
            heuristic_profile_id="heuristic_v1_medium",
            randomness=0.1,
            think_time_ms=500,
            use_neural_net=False,
            notes=(
                "Easy square8 2p tier backed by medium-strength heuristic weights. "
                "Must beat D1 (random) at 55%+ win rate."
            ),
        ),
        # D3 – CMA-ES tuned heuristic on square8, 2-player.
        (3, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=3,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.HEURISTIC,
            model_id="heuristic_v1_sq8_2p",
            heuristic_profile_id="heuristic_v1_sq8_2p",
            randomness=0.05,  # Reduced from 0.2 to beat D2
            think_time_ms=3500,  # Increased for stronger play
            use_neural_net=False,
            notes=(
                "Lower-mid square8 2p tier using CMA-ES tuned heuristic "
                "weights. Must beat D2 at 55%+ win rate."
            ),
        ),
        # D4 – mid minimax on square8, 2-player (neural/NNUE).
        (4, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=4,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.MINIMAX,
            model_id="nnue_square8_2p",
            heuristic_profile_id="heuristic_v1_sq8_2p",
            randomness=0.08,
            think_time_ms=2800,
            use_neural_net=True,
            notes=(
                "Mid square8 2p tier using minimax with NNUE neural "
                "evaluation for stronger positional assessment."
            ),
        ),
        # D5 – upper-mid minimax on square8, 2-player (neural/NNUE).
        (5, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=5,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.MINIMAX,
            model_id="nnue_square8_2p",
            heuristic_profile_id="heuristic_v1_sq8_2p",
            randomness=0.05,
            think_time_ms=5500,
            use_neural_net=True,
            notes=(
                "Upper-mid square8 2p tier using minimax with NNUE evaluation "
                "and a higher search budget than D4."
            ),
        ),
        # D6 – high Descent on square8, 2-player (neural).
        (6, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=6,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq8_2p",
            heuristic_profile_id="heuristic_v1_sq8_2p",
            randomness=0.02,
            think_time_ms=5500,
            use_neural_net=True,
            notes=(
                "High square8 2p tier using Descent with neural guidance "
                "and larger search budget."
            ),
        ),
        # D7 – descent with the network on square8, 2-player (17 Dec 2026).
        (7, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=7,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq8_2p",
            heuristic_profile_id="heuristic_v1_sq8_2p",
            randomness=0.0,
            think_time_ms=9600,
            use_neural_net=True,
            notes=(
                "Expert square8 2p tier: level 6's descent search and network "
                "with more time. MCTS without a network here was no stronger "
                "than levels 6 and 4 (17 Dec 2026: 47% and 48% over 64 games "
                "each); descent with the network beat level 6 in 63 of 100 "
                "games and the old level 7 in 24 of 40."
            ),
        ),
        # D8 – strong expert MCTS on square8, 2-player (neural).
        (8, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=8,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.MCTS,
            model_id="ringrift_best_sq8_2p",
            heuristic_profile_id="heuristic_v1_sq8_2p",
            randomness=0.0,
            think_time_ms=9600,
            use_neural_net=True,
            notes=(
                "Strong expert square8 2p tier using MCTS with neural "
                "guidance and larger search budget."
            ),
        ),
        # D9 – master Gumbel MCTS on square8, 2-player.
        (9, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=9,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.GUMBEL_MCTS,
            model_id="ringrift_best_sq8_2p",
            heuristic_profile_id="heuristic_v1_sq8_2p",
            randomness=0.0,
            think_time_ms=12600,
            use_neural_net=True,
            notes=(
                "Master square8 2p tier using Gumbel MCTS with extended "
                "search budget (strongest per benchmarks)."
            ),
        ),
        # D10 – grandmaster Gumbel MCTS on square8, 2-player.
        (10, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=10,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.GUMBEL_MCTS,
            model_id="ringrift_best_sq8_2p",
            heuristic_profile_id="heuristic_v1_sq8_2p",
            randomness=0.0,
            think_time_ms=16000,
            use_neural_net=True,
            notes=(
                "Grandmaster square8 2p tier using maximum strength "
                "Gumbel MCTS configuration."
            ),
        ),
        # D11 – ultimate Gumbel MCTS on square8, 2-player.
        (11, BoardType.SQUARE8, 2): LadderTierConfig(
            difficulty=11,
            board_type=BoardType.SQUARE8,
            num_players=2,
            ai_type=AIType.GUMBEL_MCTS,
            model_id="ringrift_best_sq8_2p",
            heuristic_profile_id="heuristic_v1_sq8_2p",
            randomness=0.0,
            think_time_ms=60000,  # 60 seconds per move
            use_neural_net=True,
            notes=(
                "Ultimate square8 2p tier using Gumbel MCTS with 60s think time. "
                "Intended to be nearly unbeatable by humans."
            ),
        ),
    }


def _build_default_square19_two_player_configs() -> dict[
    LadderKey, LadderTierConfig
]:
    """Return ladder assignments for square19 2-player tiers.

    These entries use the same difficulty mapping as square8 but with
    adjusted think times for the larger board. Experimental tiers
    primarily intended for evaluation/gating and multi-board smoke tests.
    """
    return {
        # D2 – easy heuristic baseline on square19, 2-player.
        (2, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=2,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.HEURISTIC,
            model_id="heuristic_v1_sq19_2p",
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.3,
            think_time_ms=300,
            use_neural_net=False,
            notes="Easy square19 2p tier using heuristic evaluation.",
        ),
        # D3 – lower-mid Descent on square19, 2-player (neural).
        # NOTE: Minimax is too slow on 19x19, Descent + NN performs better.
        (3, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=3,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq19_2p",
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.15,
            think_time_ms=2500,
            use_neural_net=True,
            notes="Lower-mid square19 2p tier using Descent + NN (minimax too slow).",
        ),
        # D4 – mid Descent on square19, 2-player (neural).
        # NOTE: Minimax is too slow on 19x19, Descent + NN performs better.
        (4, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=4,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq19_2p",
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.08,
            think_time_ms=4000,
            use_neural_net=True,
            notes="Mid square19 2p tier using Descent + NN (minimax too slow).",
        ),
        # D5 – upper-mid Descent on square19, 2-player (neural).
        (5, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=5,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq19_2p",
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.05,
            think_time_ms=6000,
            use_neural_net=True,
            notes="Upper-mid square19 2p tier using Descent + NN.",
        ),
        # D6 – high Descent on square19, 2-player (neural).
        (6, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=6,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq19_2p",
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.02,
            think_time_ms=8000,
            use_neural_net=True,
            notes="High square19 2p tier using Descent with neural guidance.",
        ),
        # D7 – expert MCTS on square19, 2-player (heuristic-only).
        (7, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=7,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.MCTS,
            model_id=None,
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.0,
            think_time_ms=11000,
            use_neural_net=False,
            notes="Expert square19 2p tier using heuristic-only MCTS.",
        ),
        # D8 – strong expert MCTS on square19, 2-player (neural).
        (8, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=8,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.MCTS,
            model_id="ringrift_best_sq19_2p",
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.0,
            think_time_ms=14000,
            use_neural_net=True,
            notes="Strong expert square19 2p tier using MCTS + NN.",
        ),
        # D9 – master Gumbel MCTS on square19, 2-player.
        (9, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=9,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.GUMBEL_MCTS,
            model_id="ringrift_best_sq19_2p",
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.0,
            think_time_ms=18000,
            use_neural_net=True,
            notes="Master square19 2p tier using Gumbel MCTS with neural.",
        ),
        # D10 – grandmaster Gumbel MCTS on square19, 2-player.
        (10, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=10,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.GUMBEL_MCTS,
            model_id="ringrift_best_sq19_2p",
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.0,
            think_time_ms=24000,
            use_neural_net=True,
            notes="Grandmaster square19 2p tier using Gumbel MCTS.",
        ),
        # D11 – ultimate Gumbel MCTS on square19, 2-player.
        (11, BoardType.SQUARE19, 2): LadderTierConfig(
            difficulty=11,
            board_type=BoardType.SQUARE19,
            num_players=2,
            ai_type=AIType.GUMBEL_MCTS,
            model_id="ringrift_best_sq19_2p",
            heuristic_profile_id="heuristic_v1_sq19_2p",
            randomness=0.0,
            think_time_ms=90000,  # 90 seconds for larger board
            use_neural_net=True,
            notes="Ultimate square19 2p tier using Gumbel MCTS with 90s think time.",
        ),
    }


def _build_default_hex_two_player_configs() -> dict[
    LadderKey, LadderTierConfig
]:
    """Return ladder assignments for hexagonal 2-player tiers.

    These entries use the same difficulty mapping as square8 but with
    adjusted think times for the larger hex board. Experimental until
    dedicated hex-tuned weights are available.
    """
    return {
        # D2 – easy heuristic on hexagonal, 2-player.
        (2, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=2,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.HEURISTIC,
            model_id="heuristic_v1_hex_2p",
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.3,
            think_time_ms=300,
            use_neural_net=False,
            notes="Easy hex 2p tier using heuristic evaluation.",
        ),
        # D3 – lower-mid Descent on hexagonal, 2-player (neural).
        # NOTE: Minimax is too slow on 469-space hex, Descent + NN performs better.
        (3, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=3,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_hexagonal_2p",
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.15,
            think_time_ms=2500,
            use_neural_net=True,
            notes="Lower-mid hex 2p tier using Descent + NN (minimax too slow).",
        ),
        # D4 – mid Descent on hexagonal, 2-player (neural).
        # NOTE: Minimax is too slow on 469-space hex, Descent + NN performs better.
        (4, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=4,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_hexagonal_2p",
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.08,
            think_time_ms=4000,
            use_neural_net=True,
            notes="Mid hex 2p tier using Descent + NN (minimax too slow).",
        ),
        # D5 – upper-mid Descent on hexagonal, 2-player (neural).
        (5, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=5,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_hexagonal_2p",
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.05,
            think_time_ms=6000,
            use_neural_net=True,
            notes="Upper-mid hex 2p tier using Descent + NN.",
        ),
        # D6 – high Descent on hexagonal, 2-player (neural).
        (6, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=6,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_hexagonal_2p",
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.02,
            think_time_ms=8000,
            use_neural_net=True,
            notes="High hex 2p tier using Descent with neural guidance.",
        ),
        # D7 – expert MCTS on hexagonal, 2-player (heuristic-only).
        (7, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=7,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.MCTS,
            model_id=None,
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.0,
            think_time_ms=11000,
            use_neural_net=False,
            notes="Expert hex 2p tier using heuristic-only MCTS.",
        ),
        # D8 – strong expert MCTS on hexagonal, 2-player (neural).
        (8, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=8,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.MCTS,
            model_id="ringrift_best_hexagonal_2p",
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.0,
            think_time_ms=14000,
            use_neural_net=True,
            notes="Strong expert hex 2p tier using MCTS + NN.",
        ),
        # D9 – master Gumbel MCTS on hexagonal, 2-player.
        (9, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=9,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.GUMBEL_MCTS,
            model_id="ringrift_best_hexagonal_2p",
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.0,
            think_time_ms=18000,
            use_neural_net=True,
            notes="Master hex 2p tier using Gumbel MCTS with neural.",
        ),
        # D10 – grandmaster Gumbel MCTS on hexagonal, 2-player.
        (10, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=10,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.GUMBEL_MCTS,
            model_id="ringrift_best_hexagonal_2p",
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.0,
            think_time_ms=24000,
            use_neural_net=True,
            notes="Grandmaster hex 2p tier using Gumbel MCTS.",
        ),
        # D11 – ultimate Gumbel MCTS on hexagonal, 2-player.
        (11, BoardType.HEXAGONAL, 2): LadderTierConfig(
            difficulty=11,
            board_type=BoardType.HEXAGONAL,
            num_players=2,
            ai_type=AIType.GUMBEL_MCTS,
            model_id="ringrift_best_hexagonal_2p",
            heuristic_profile_id="heuristic_v1_hex_2p",
            randomness=0.0,
            think_time_ms=90000,  # 90 seconds for larger board
            use_neural_net=True,
            notes="Ultimate hex 2p tier using Gumbel MCTS with 90s think time.",
        ),
    }


def _build_default_generic_board_configs(
    board_type: BoardType,
    num_players: int,
    heuristic_profile_id: str,
    think_time_by_difficulty: dict[int, int],
) -> dict[LadderKey, LadderTierConfig]:
    """Return ladder assignments for (board_type, num_players) using shared defaults.

    These are intentionally conservative defaults for boards/player counts that
    do not yet have fully calibrated heuristic profiles or promoted neural
    checkpoints. They exist primarily so the training loop can promote
    per-tier model_id / heuristic_profile_id values via runtime overrides.

    NOTE: For square19 and hexagonal boards, D3-6 use Descent + NN instead of
    minimax/MCTS because minimax is prohibitively slow on larger boards and
    Descent + NN outperforms plain MCTS per benchmarks.
    """

    if num_players < 2 or num_players > 4:  # pragma: no cover - defensive
        raise ValueError("num_players must be 2, 3, or 4")

    best_model_prefix = {
        BoardType.SQUARE8: "ringrift_best_sq8",
        BoardType.SQUARE19: "ringrift_best_sq19",
        BoardType.HEXAGONAL: "ringrift_best_hexagonal",
    }[board_type]

    nnue_model_id = f"nnue_{board_type.value}_{num_players}p"
    best_model_id = f"{best_model_prefix}_{num_players}p"

    def _think(difficulty: int, fallback: int) -> int:
        return int(think_time_by_difficulty.get(difficulty, fallback))

    # Large boards (sq19, hex) use Descent + NN for D3-6 (minimax too slow, Descent beats MCTS)
    is_large_board = board_type in (BoardType.SQUARE19, BoardType.HEXAGONAL)

    # For D3-4: large boards use Descent + NN, small boards use Minimax
    d3_d4_ai_type = AIType.DESCENT if is_large_board else AIType.MINIMAX
    d3_d4_note = " (Descent + NN - minimax too slow)" if is_large_board else ""

    return {
        (2, board_type, num_players): LadderTierConfig(
            difficulty=2,
            board_type=board_type,
            num_players=num_players,
            ai_type=AIType.HEURISTIC,
            model_id=heuristic_profile_id,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.3,
            think_time_ms=_think(2, 300),
            use_neural_net=False,
            notes=f"Easy {board_type.value} {num_players}p tier using heuristic evaluation.",
        ),
        (3, board_type, num_players): LadderTierConfig(
            difficulty=3,
            board_type=board_type,
            num_players=num_players,
            ai_type=d3_d4_ai_type,
            model_id=best_model_id if is_large_board else None,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.15,
            think_time_ms=_think(3, 2500),
            use_neural_net=is_large_board,
            notes=f"Lower-mid {board_type.value} {num_players}p tier{d3_d4_note}.",
        ),
        (4, board_type, num_players): LadderTierConfig(
            difficulty=4,
            board_type=board_type,
            num_players=num_players,
            ai_type=d3_d4_ai_type,
            model_id=best_model_id if is_large_board else nnue_model_id,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.08,
            think_time_ms=_think(4, 4000),
            use_neural_net=True,  # All D4 use neural (NNUE for small, Descent for large)
            notes=f"Mid {board_type.value} {num_players}p tier{d3_d4_note}.",
        ),
        # D5-6: Descent + NN for all boards (replaces plain MCTS per benchmarks)
        (5, board_type, num_players): LadderTierConfig(
            difficulty=5,
            board_type=board_type,
            num_players=num_players,
            ai_type=AIType.DESCENT,
            model_id=best_model_id,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.05,
            think_time_ms=_think(5, 6000),
            use_neural_net=True,
            notes=f"Upper-mid {board_type.value} {num_players}p tier using Descent + NN.",
        ),
        (6, board_type, num_players): LadderTierConfig(
            difficulty=6,
            board_type=board_type,
            num_players=num_players,
            ai_type=AIType.DESCENT,
            model_id=best_model_id,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.02,
            think_time_ms=_think(6, 8000),
            use_neural_net=True,
            notes=f"High {board_type.value} {num_players}p tier using Descent with neural.",
        ),
        # D7: heuristic-only MCTS, D8: neural MCTS
        (7, board_type, num_players): LadderTierConfig(
            difficulty=7,
            board_type=board_type,
            num_players=num_players,
            ai_type=AIType.MCTS,
            model_id=None,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.0,
            think_time_ms=_think(7, 11000),
            use_neural_net=False,
            notes=f"Expert {board_type.value} {num_players}p tier using heuristic-only MCTS.",
        ),
        (8, board_type, num_players): LadderTierConfig(
            difficulty=8,
            board_type=board_type,
            num_players=num_players,
            ai_type=AIType.MCTS,
            model_id=best_model_id,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.0,
            think_time_ms=_think(8, 14000),
            use_neural_net=True,
            notes=f"Strong expert {board_type.value} {num_players}p tier using MCTS + NN.",
        ),
        (9, board_type, num_players): LadderTierConfig(
            difficulty=9,
            board_type=board_type,
            num_players=num_players,
            ai_type=AIType.GUMBEL_MCTS,
            model_id=best_model_id,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.0,
            think_time_ms=_think(9, 18000),
            use_neural_net=True,
            notes=f"Master {board_type.value} {num_players}p tier using Gumbel MCTS (strongest).",
        ),
        (10, board_type, num_players): LadderTierConfig(
            difficulty=10,
            board_type=board_type,
            num_players=num_players,
            ai_type=AIType.GUMBEL_MCTS,
            model_id=best_model_id,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.0,
            think_time_ms=_think(10, 24000),
            use_neural_net=True,
            notes=f"Grandmaster {board_type.value} {num_players}p tier using max Gumbel MCTS.",
        ),
        (11, board_type, num_players): LadderTierConfig(
            difficulty=11,
            board_type=board_type,
            num_players=num_players,
            ai_type=AIType.GUMBEL_MCTS,
            model_id=best_model_id,
            heuristic_profile_id=heuristic_profile_id,
            randomness=0.0,
            think_time_ms=_think(11, 90000),  # 90s for ultimate
            use_neural_net=True,
            notes=f"Ultimate {board_type.value} {num_players}p tier using Gumbel MCTS extended.",
        ),
    }


def _build_default_square19_three_player_configs() -> dict[
    LadderKey, LadderTierConfig
]:
    """Return ladder assignments for square19 3-player tiers (default heuristics)."""
    return _build_default_generic_board_configs(
        board_type=BoardType.SQUARE19,
        num_players=3,
        heuristic_profile_id="heuristic_v1_sq19_3p",
        think_time_by_difficulty={
            2: 350,
            3: 2700,
            4: 4300,
            5: 6500,
            6: 9000,
            7: 12500,
            8: 15500,
            9: 20000,
            10: 26000,
            11: 90000,
        },
    )


def _build_default_square19_four_player_configs() -> dict[
    LadderKey, LadderTierConfig
]:
    """Return ladder assignments for square19 4-player tiers (default heuristics)."""
    return _build_default_generic_board_configs(
        board_type=BoardType.SQUARE19,
        num_players=4,
        heuristic_profile_id="heuristic_v1_sq19_4p",
        think_time_by_difficulty={
            2: 400,
            3: 3000,
            4: 4800,
            5: 7000,
            6: 10000,
            7: 14000,
            8: 17000,
            9: 22000,
            10: 28000,
            11: 90000,
        },
    )


def _build_default_hex_three_player_configs() -> dict[
    LadderKey, LadderTierConfig
]:
    """Return ladder assignments for hexagonal 3-player tiers (default heuristics)."""
    return _build_default_generic_board_configs(
        board_type=BoardType.HEXAGONAL,
        num_players=3,
        heuristic_profile_id="heuristic_v1_hex_3p",
        think_time_by_difficulty={
            2: 350,
            3: 2700,
            4: 4300,
            5: 6500,
            6: 9000,
            7: 12500,
            8: 15500,
            9: 20000,
            10: 26000,
            11: 90000,
        },
    )


def _build_default_hex_four_player_configs() -> dict[
    LadderKey, LadderTierConfig
]:
    """Return ladder assignments for hexagonal 4-player tiers (default heuristics)."""
    return _build_default_generic_board_configs(
        board_type=BoardType.HEXAGONAL,
        num_players=4,
        heuristic_profile_id="heuristic_v1_hex_4p",
        think_time_by_difficulty={
            2: 400,
            3: 3000,
            4: 4800,
            5: 7000,
            6: 10000,
            7: 14000,
            8: 17000,
            9: 22000,
            10: 28000,
            11: 90000,
        },
    )


def _build_default_square8_three_player_configs() -> dict[
    LadderKey, LadderTierConfig
]:
    """Return ladder assignments for square8 3-player tiers.

    These tiers use the same difficulty mapping as 2-player but with
    3-player-optimised heuristic profile where available.
    """
    return {
        # D2 – easy heuristic on square8, 3-player.
        (2, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=2,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.HEURISTIC,
            model_id="heuristic_v1_sq8_3p",
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.3,
            think_time_ms=250,
            use_neural_net=False,
            notes="Easy square8 3p tier using heuristic evaluation.",
        ),
        # D3 – lower-mid minimax on square8, 3-player (non-neural).
        (3, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=3,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.MINIMAX,
            model_id="v1-minimax-3p-3",
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.15,
            think_time_ms=2000,
            use_neural_net=False,
            notes="Lower-mid square8 3p tier using minimax (non-neural).",
        ),
        # D4 – mid minimax on square8, 3-player (hand-written evaluation).
        # 15 Dec 2026 match, one NNUE seat vs hand-evaluation seats at this tier's
        # settings: the NNUE seat won 30% of 60 games (fair share 33%),
        # so this tier uses the hand-written evaluation until a better
        # 3-player NNUE exists. Set use_neural_net=True to restore it.
        (4, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=4,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.MINIMAX,
            model_id="nnue_square8_3p",
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.08,
            think_time_ms=3200,
            use_neural_net=False,
            notes="Mid square8 3p tier using minimax with the hand-written evaluation.",
        ),
        # D5 – upper-mid MCTS on square8, 3-player (non-neural).
        (5, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=5,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.MCTS,
            model_id="v1-mcts-3p-5",
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.05,
            think_time_ms=4500,
            use_neural_net=False,
            notes="Upper-mid square8 3p tier using MCTS (non-neural).",
        ),
        # D6 – high MCTS on square8, 3-player (neural).
        (6, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=6,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.MCTS,
            model_id="ringrift_best_sq8_3p",
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.02,
            think_time_ms=6000,
            use_neural_net=True,
            notes="High square8 3p tier using MCTS with neural guidance.",
        ),
        # D7 – expert MCTS on square8, 3-player (heuristic-only).
        (7, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=7,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.MCTS,
            model_id=None,
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.0,
            think_time_ms=8500,
            use_neural_net=False,
            notes="Expert square8 3p tier using heuristic-only MCTS.",
        ),
        # D8 – strong expert MCTS on square8, 3-player (neural).
        (8, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=8,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.MCTS,
            model_id="ringrift_best_sq8_3p",
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.0,
            think_time_ms=11000,
            use_neural_net=True,
            notes="Strong expert square8 3p tier using MCTS with neural.",
        ),
        # D9 – master Descent on square8, 3-player.
        (9, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=9,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq8_3p",
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.0,
            think_time_ms=14000,
            use_neural_net=True,
            notes="Master square8 3p tier using Descent with neural.",
        ),
        # D10 – grandmaster Descent on square8, 3-player.
        (10, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=10,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq8_3p",
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.0,
            think_time_ms=18000,
            use_neural_net=True,
            notes="Grandmaster square8 3p tier using strongest Descent.",
        ),
        # D11 – ultimate Descent on square8, 3-player.
        (11, BoardType.SQUARE8, 3): LadderTierConfig(
            difficulty=11,
            board_type=BoardType.SQUARE8,
            num_players=3,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq8_3p",
            heuristic_profile_id="heuristic_v1_sq8_3p",
            randomness=0.0,
            think_time_ms=75000,  # 75s for 3-player
            use_neural_net=True,
            notes="Ultimate square8 3p tier using Descent with 75s think time.",
        ),
    }


def _build_default_square8_four_player_configs() -> dict[
    LadderKey, LadderTierConfig
]:
    """Return ladder assignments for square8 4-player tiers.

    These tiers use the same difficulty mapping as 2-player but with
    4-player-optimised heuristic profile where available.
    """
    return {
        # D2 – easy heuristic on square8, 4-player.
        (2, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=2,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.HEURISTIC,
            model_id="heuristic_v1_sq8_4p",
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.3,
            think_time_ms=300,
            use_neural_net=False,
            notes="Easy square8 4p tier using heuristic evaluation.",
        ),
        # D3 – lower-mid minimax on square8, 4-player (non-neural).
        (3, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=3,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.MINIMAX,
            model_id="v1-minimax-4p-3",
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.15,
            think_time_ms=2200,
            use_neural_net=False,
            notes="Lower-mid square8 4p tier using minimax (non-neural).",
        ),
        # D4 – mid minimax on square8, 4-player (hand-written evaluation).
        # 15 Dec 2026 match, one NNUE seat vs hand-evaluation seats at this tier's
        # settings: the NNUE seat won 14% of 80 games (fair share 25%),
        # so this tier uses the hand-written evaluation until a better
        # 4-player NNUE exists. Set use_neural_net=True to restore it.
        (4, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=4,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.MINIMAX,
            model_id="nnue_square8_4p",
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.08,
            think_time_ms=3500,
            use_neural_net=False,
            notes="Mid square8 4p tier using minimax with the hand-written evaluation.",
        ),
        # D5 – upper-mid MCTS on square8, 4-player (non-neural).
        (5, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=5,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.MCTS,
            model_id="v1-mcts-4p-5",
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.05,
            think_time_ms=5000,
            use_neural_net=False,
            notes="Upper-mid square8 4p tier using MCTS (non-neural).",
        ),
        # D6 – high MCTS on square8, 4-player (neural).
        (6, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=6,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.MCTS,
            model_id="ringrift_best_sq8_4p",
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.02,
            think_time_ms=6500,
            use_neural_net=True,
            notes="High square8 4p tier using MCTS with neural guidance.",
        ),
        # D7 – expert MCTS on square8, 4-player (heuristic-only).
        (7, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=7,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.MCTS,
            model_id=None,
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.0,
            think_time_ms=9000,
            use_neural_net=False,
            notes="Expert square8 4p tier using heuristic-only MCTS.",
        ),
        # D8 – strong expert MCTS on square8, 4-player (neural).
        (8, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=8,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.MCTS,
            model_id="ringrift_best_sq8_4p",
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.0,
            think_time_ms=12000,
            use_neural_net=True,
            notes="Strong expert square8 4p tier using MCTS with neural.",
        ),
        # D9 – master Descent on square8, 4-player.
        (9, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=9,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq8_4p",
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.0,
            think_time_ms=15000,
            use_neural_net=True,
            notes="Master square8 4p tier using Descent with neural.",
        ),
        # D10 – grandmaster Descent on square8, 4-player.
        (10, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=10,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq8_4p",
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.0,
            think_time_ms=20000,
            use_neural_net=True,
            notes="Grandmaster square8 4p tier using strongest Descent.",
        ),
        # D11 – ultimate Descent on square8, 4-player.
        (11, BoardType.SQUARE8, 4): LadderTierConfig(
            difficulty=11,
            board_type=BoardType.SQUARE8,
            num_players=4,
            ai_type=AIType.DESCENT,
            model_id="ringrift_best_sq8_4p",
            heuristic_profile_id="heuristic_v1_sq8_4p",
            randomness=0.0,
            think_time_ms=90000,  # 90s for 4-player
            use_neural_net=True,
            notes="Ultimate square8 4p tier using Descent with 90s think time.",
        ),
    }


def _build_hex8_two_player_configs() -> dict[LadderKey, LadderTierConfig]:
    """Ladder assignments for hex8 2-player tiers.

    hex8 is the project's strongest trained config (Elo ~1968).
    Lower difficulties use heuristic, higher difficulties use the
    trained neural network via Gumbel MCTS.
    """
    return {
        (1, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=1, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.RANDOM, model_id=None, heuristic_profile_id=None,
            randomness=0.5, think_time_ms=150, use_neural_net=False,
            notes="Random baseline for hex8 2p.",
        ),
        (2, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=2, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.HEURISTIC, model_id=None, heuristic_profile_id=None,
            randomness=0.15, think_time_ms=500, use_neural_net=False,
            notes="Easy heuristic for hex8 2p.",
        ),
        (3, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=3, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.HEURISTIC, model_id=None, heuristic_profile_id=None,
            randomness=0.05, think_time_ms=1000, use_neural_net=False,
            notes="Strong heuristic for hex8 2p.",
        ),
        (4, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=4, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.MINIMAX, model_id="nnue_hex8_2p",
            heuristic_profile_id=None,
            randomness=0.05, think_time_ms=3000, use_neural_net=True,
            notes="Minimax with neural eval for hex8 2p.",
        ),
        (5, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=5, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.MINIMAX, model_id="nnue_hex8_2p",
            heuristic_profile_id=None,
            randomness=0.02, think_time_ms=5000, use_neural_net=True,
            notes="Strong minimax with neural eval for hex8 2p.",
        ),
        (6, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=6, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.DESCENT, model_id="canonical_hex8_2p",
            heuristic_profile_id=None,
            randomness=0.02, think_time_ms=8000, use_neural_net=True,
            notes="Descent with neural guidance for hex8 2p.",
        ),
        (7, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=7, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.MCTS, model_id="canonical_hex8_2p",
            heuristic_profile_id=None,
            randomness=0.02, think_time_ms=10000, use_neural_net=True,
            notes="MCTS with neural guidance for hex8 2p.",
        ),
        (8, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=8, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.GUMBEL_MCTS, model_id="canonical_hex8_2p",
            heuristic_profile_id=None,
            randomness=0.01, think_time_ms=15000, use_neural_net=True,
            notes="Gumbel MCTS with 1968-Elo neural network for hex8 2p.",
        ),
        (9, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=9, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.GUMBEL_MCTS, model_id="canonical_hex8_2p",
            heuristic_profile_id=None,
            randomness=0.005, think_time_ms=20000, use_neural_net=True,
            notes="Strong Gumbel MCTS with 1968-Elo neural network for hex8 2p.",
        ),
        (10, BoardType.HEX8, 2): LadderTierConfig(
            difficulty=10, board_type=BoardType.HEX8, num_players=2,
            ai_type=AIType.GUMBEL_MCTS, model_id="canonical_hex8_2p",
            heuristic_profile_id=None,
            randomness=0.0, think_time_ms=30000, use_neural_net=True,
            notes="Maximum strength Gumbel MCTS with 1968-Elo hex8 2p model.",
        ),
    }


def _build_hex8_multiplayer_configs(
    num_players: int,
    think_time_by_difficulty: dict[int, int],
) -> dict[LadderKey, LadderTierConfig]:
    """Ladder assignments for hex8 3-player and 4-player tiers.

    Modelled on the square8 3p/4p ladders (hex8 has 61 cells, square8 64).
    Before these entries existed hex8 3-4p fell through to the generic
    difficulty profiles in ``app.main``, so level 4 ran minimax with the
    3-4p NNUE, an evaluation the square8 3-4p ladder dropped on 15 Dec 2026
    because it lost to the hand-written evaluation (NNUE seat won 30% of
    3p games, fair 33%; 14% of 4p games, fair 25%). D4 therefore uses the
    hand-written evaluation here too. The network tiers use
    ``canonical_hex8_{n}p`` (the same weights as ``ringrift_best_hex8_{n}p``).
    """
    if num_players not in (3, 4):  # pragma: no cover - defensive
        raise ValueError("hex8 multiplayer ladder is for 3 or 4 players")

    board = BoardType.HEX8
    profile = f"heuristic_v1_hex8_{num_players}p"
    nn_model = f"canonical_hex8_{num_players}p"
    nnue_model = f"nnue_hex8_{num_players}p"
    tag = f"hex8 {num_players}p"

    def _tier(
        difficulty: int,
        ai_type: AIType,
        model_id: str | None,
        randomness: float,
        use_neural_net: bool,
        notes: str,
    ) -> LadderTierConfig:
        return LadderTierConfig(
            difficulty=difficulty,
            board_type=board,
            num_players=num_players,
            ai_type=ai_type,
            model_id=model_id,
            heuristic_profile_id=profile,
            randomness=randomness,
            think_time_ms=think_time_by_difficulty[difficulty],
            use_neural_net=use_neural_net,
            notes=notes,
        )

    return {
        (2, board, num_players): _tier(
            2, AIType.HEURISTIC, profile, 0.3, False,
            f"Easy {tag} tier using heuristic evaluation.",
        ),
        (3, board, num_players): _tier(
            3, AIType.MINIMAX, None, 0.15, False,
            f"Lower-mid {tag} tier using minimax (non-neural).",
        ),
        # D4 – hand-written evaluation, not the 3-4p NNUE (see docstring).
        # Set use_neural_net=True to try the NNUE again once one beats it.
        (4, board, num_players): _tier(
            4, AIType.MINIMAX, nnue_model, 0.08, False,
            f"Mid {tag} tier using minimax with the hand-written evaluation.",
        ),
        (5, board, num_players): _tier(
            5, AIType.MCTS, None, 0.05, False,
            f"Upper-mid {tag} tier using MCTS (non-neural).",
        ),
        (6, board, num_players): _tier(
            6, AIType.MCTS, nn_model, 0.02, True,
            f"High {tag} tier using MCTS with neural guidance.",
        ),
        (7, board, num_players): _tier(
            7, AIType.MCTS, None, 0.0, False,
            f"Expert {tag} tier using heuristic-only MCTS.",
        ),
        (8, board, num_players): _tier(
            8, AIType.MCTS, nn_model, 0.0, True,
            f"Strong expert {tag} tier using MCTS with neural.",
        ),
        (9, board, num_players): _tier(
            9, AIType.DESCENT, nn_model, 0.0, True,
            f"Master {tag} tier using Descent with neural.",
        ),
        (10, board, num_players): _tier(
            10, AIType.DESCENT, nn_model, 0.0, True,
            f"Grandmaster {tag} tier using strongest Descent.",
        ),
    }


def _build_hex8_three_player_configs() -> dict[LadderKey, LadderTierConfig]:
    """hex8 3-player tiers; think times match square8 3p."""
    return _build_hex8_multiplayer_configs(
        num_players=3,
        think_time_by_difficulty={
            2: 250, 3: 2000, 4: 3200, 5: 4500, 6: 6000,
            7: 8500, 8: 11000, 9: 14000, 10: 18000,
        },
    )


def _build_hex8_four_player_configs() -> dict[LadderKey, LadderTierConfig]:
    """hex8 4-player tiers; think times match square8 4p."""
    return _build_hex8_multiplayer_configs(
        num_players=4,
        think_time_by_difficulty={
            2: 300, 3: 2200, 4: 3500, 5: 5000, 6: 6500,
            7: 9000, 8: 12000, 9: 15000, 10: 20000,
        },
    )


# Levels 8-10 play level 7's search with more time (user decision, 15 Dec
# 2026). After the MCTS fixes of 15 Dec, level 7 (MCTS on both boards then)
# beat level 6 in 17 of 20 square8 and 18 of 20 hex8 games, and level 9
# (Gumbel) in 14 of 14 (default mode) and 11 of 16 (tree mode).
_LEVEL_7_TIME_FACTOR = {8: 1.5, 9: 2.0, 10: 3.0}


def _levels_8_to_10_from_level_7(
    configs: dict[LadderKey, LadderTierConfig],
) -> dict[LadderKey, LadderTierConfig]:
    """Rebuild levels 8-10 as level 7 with 1.5x, 2x and 3x its think time.

    Of the entries above for levels 8-10 only the randomness is kept, where it
    is lower than level 7's. Without a level 7 entry for the same board and
    player count a tier is left unchanged.
    """
    out = dict(configs)
    for (difficulty, board_type, num_players), cfg in configs.items():
        factor = _LEVEL_7_TIME_FACTOR.get(difficulty)
        base = configs.get((7, board_type, num_players))
        if factor is None or base is None:
            continue
        out[(difficulty, board_type, num_players)] = replace(
            base,
            difficulty=difficulty,
            randomness=min(base.randomness, cfg.randomness),
            think_time_ms=round(base.think_time_ms * factor),
            notes=(
                f"Level 7 search ({base.ai_type.value}) with {factor:g}x its "
                "think time; see _levels_8_to_10_from_level_7."
            ),
        )
    return out


# Hex8 2-player levels 9-10 play Gumbel tree search with network leaf values in
# level 7's 2x and 3x time (user decision, 23 Dec 2026). At 15 s a move it beat
# level 8 (the level 7 search with 1.5x time) 31-9 over 20 new openings, each
# played from both sides (paired score 77.5% +- 14.2 points). Levels 9 and 10
# themselves have not been matched against the search they replace.
_GUMBEL_NETWORK_TREE_TIERS: tuple[LadderKey, ...] = (
    (9, BoardType.HEX8, 2),
    (10, BoardType.HEX8, 2),
)


def _with_gumbel_network_tree(
    configs: dict[LadderKey, LadderTierConfig],
) -> dict[LadderKey, LadderTierConfig]:
    """Switch ``_GUMBEL_NETWORK_TREE_TIERS`` to Gumbel, keeping time and model."""
    out = dict(configs)
    for key in _GUMBEL_NETWORK_TREE_TIERS:
        tier = out[key]
        if not (tier.use_neural_net and tier.model_id):
            raise ValueError(f"Gumbel network tree tier {key} has no network")
        out[key] = replace(
            tier,
            ai_type=AIType.GUMBEL_MCTS,
            gumbel_network_tree=True,
            notes=(
                "Gumbel tree search with network leaf values; see "
                "_GUMBEL_NETWORK_TREE_TIERS."
            ),
        )
    return out


# Descent tiers that also run the whole-turn win search (turn_tactics, up to
# 10% of the think time). Square8 2p levels 7-10 (17 Dec 2026): with fair
# timing, level 7 with it beat the same tier without it 33-7 and level 4 33-7.
# The rest were approved by the user on 19 Dec 2026 from fair-timing A/B
# matches of 18 Dec, win search vs the same tier without it: square8 2p
# level 6 won 27 of 40, hex8 2p level 6 27 of 40, square19 2p level 3 23 of 40,
# square19 3p level 3 17 of 30 (an even share is 10). Square19 levels 4-6 use
# the same Descent search with more time and are included untested. Hexagonal
# is left out: 10 of 20, and no turn win was found there in 244 searches.
_TURN_WIN_SEARCH_TIERS: frozenset[LadderKey] = frozenset(
    [(d, BoardType.SQUARE8, 2) for d in (6, 7, 8, 9, 10)]
    + [(6, BoardType.HEX8, 2)]
    + [(d, BoardType.SQUARE19, n) for d in (3, 4, 5, 6) for n in (2, 3)]
)


def _with_turn_win_search(
    configs: dict[LadderKey, LadderTierConfig],
) -> dict[LadderKey, LadderTierConfig]:
    """Turn the win search on for ``_TURN_WIN_SEARCH_TIERS`` (Descent only)."""
    out = dict(configs)
    for key in _TURN_WIN_SEARCH_TIERS:
        tier = out.get(key)
        if tier is None or tier.ai_type != AIType.DESCENT:
            raise ValueError(f"turn win search tier {key} is not a Descent tier")
        out[key] = replace(
            tier,
            turn_tactics=True,
            notes=(
                f"{tier.notes} Adds the whole-turn win search "
                "(turn_tactics, up to 10% of the think time)."
            ),
        )
    return out


# Two-player tiers with whole-turn checks in front of the method
# (app/ai/turn_guard.py), approved by the user on 23 Dec 2026. "win": take a win
# that the rest of this turn allows. "full": also leave out moves that let the
# opponent win next turn, while any other move is left. Level 2 stays easy: it
# never misses a win this turn but can still blunder. Level 1 stays random. At
# 1 s a move, five methods with "full" won 143 of 150 square8 and 126 of 150
# hex8 games against themselves without it.
_TURN_GUARD_TIERS: dict[LadderKey, Literal["win", "full"]] = {
    (d, board, 2): "win" if d == 2 else "full"
    for board in (BoardType.SQUARE8, BoardType.HEX8)
    for d in range(2, 11)
}


def _with_turn_guard(
    configs: dict[LadderKey, LadderTierConfig],
) -> dict[LadderKey, LadderTierConfig]:
    """Turn the whole-turn checks on for ``_TURN_GUARD_TIERS``."""
    return {key: replace(tier, turn_guard=_TURN_GUARD_TIERS.get(key)) for key, tier in configs.items()}


# Two-player square8 tiers whose whole turn is limited to 1.5 think times
# (app/ai/turn_clock.py), approved by the user on 25 Dec 2026. In 46 paired
# openings a level against itself without the limit, the average turn fell from
# 13.0 to 6.2 s (level 5) and from 19.3 to 11.5 s (level 7), the longest from 45
# and 78 s to 10 and 16 s. The cost in strength is not decided: 46.7% [37.0, 56.5]
# and 51.1% [40.2, 60.9]. Hex8 level 6 kept to its limit too rarely and stays
# without one. Levels 8-10 are copies of level 7 but were not tested, so this step
# must come after that copy.
_TURN_LIMIT_TIERS: dict[LadderKey, float] = {
    (5, BoardType.SQUARE8, 2): 1.5,
    (7, BoardType.SQUARE8, 2): 1.5,
}


def _with_turn_limit(
    configs: dict[LadderKey, LadderTierConfig],
) -> dict[LadderKey, LadderTierConfig]:
    """Limit the whole turn for ``_TURN_LIMIT_TIERS`` and no other tier."""
    return {key: replace(tier, turn_limit=_TURN_LIMIT_TIERS.get(key)) for key, tier in configs.items()}


# Tiers that the whole-turn player plays, with their ``whole_turn_...`` fields. There are
# none: it is ready for two players on square8 and hex8, but no level may use it
# before the user approves that. Like the turn limit this comes after the copy of level 7.
_WHOLE_TURN_TIERS: dict[LadderKey, dict] = {}


def _with_whole_turn(
    configs: dict[LadderKey, LadderTierConfig],
) -> dict[LadderKey, LadderTierConfig]:
    return {key: replace(tier, **_WHOLE_TURN_TIERS.get(key, {})) for key, tier in configs.items()}


_LADDER_TIER_CONFIGS: dict[LadderKey, LadderTierConfig] = _with_whole_turn(_with_turn_limit(_with_turn_guard(_with_turn_win_search(_with_gumbel_network_tree(_levels_8_to_10_from_level_7({
    **_build_default_square8_two_player_configs(),
    **_build_default_square19_two_player_configs(),
    **_build_default_hex_two_player_configs(),
    **_build_hex8_two_player_configs(),
    **_build_hex8_three_player_configs(),
    **_build_hex8_four_player_configs(),
    **_build_default_square19_three_player_configs(),
    **_build_default_square19_four_player_configs(),
    **_build_default_hex_three_player_configs(),
    **_build_default_hex_four_player_configs(),
    **_build_default_square8_three_player_configs(),
    **_build_default_square8_four_player_configs(),
}))))))


def get_ladder_tier_config(
    difficulty: int,
    board_type: BoardType,
    num_players: int,
) -> LadderTierConfig:
    """Return the LadderTierConfig for a given (difficulty, board, players).

    The lookup is exact on all three fields. Callers that want to fall back
    to legacy difficulty logic should catch KeyError and handle it
    explicitly.
    """
    key: LadderKey = (difficulty, board_type, num_players)
    try:
        return _LADDER_TIER_CONFIGS[key]
    except KeyError as exc:  # pragma: no cover - defensive error path
        available = ", ".join(
            sorted(
                f"(difficulty={d}, board_type={bt.value}, num_players={n})"
                for (d, bt, n) in _LADDER_TIER_CONFIGS
            )
        )
        raise KeyError(
            f"No ladder tier configured for difficulty={difficulty}, "
            f"board_type={board_type!r}, num_players={num_players}. "
            f"Available tiers: {available}"
        ) from exc


def list_ladder_tiers(
    board_type: BoardType | None = None,
    num_players: int | None = None,
) -> list[LadderTierConfig]:
    """Return all configured LadderTierConfig entries, optionally filtered."""
    configs = list(_LADDER_TIER_CONFIGS.values())
    if board_type is not None:
        configs = [c for c in configs if c.board_type == board_type]
    if num_players is not None:
        configs = [c for c in configs if c.num_players == num_players]
    # Deterministic ordering for debugging / tests.
    configs.sort(
        key=lambda c: (c.board_type.value, c.num_players, c.difficulty)
    )
    return configs


# =============================================================================
# Runtime Model Promotion API
# =============================================================================
# These functions allow the training loop to dynamically update which models
# are used for each difficulty tier without requiring code changes.

from app.utils.paths import AI_SERVICE_ROOT

# Runtime overrides loaded from JSON file
_RUNTIME_OVERRIDES: dict[LadderKey, dict[str, str]] = {}
_RUNTIME_OVERRIDES_LOCK = threading.RLock()
_RUNTIME_OVERRIDES_PATH = AI_SERVICE_ROOT / "data" / "ladder_runtime_overrides.json"
_RUNTIME_OVERRIDE_BOARD_TYPES: dict[str, BoardType] = {
    board.value: board for board in BoardType
}


def _parse_runtime_override_entry(
    key_str: object,
    overrides: object,
) -> tuple[LadderKey, dict[str, str]] | None:
    """Validate and parse a single runtime override entry from JSON."""
    if not isinstance(key_str, str):
        logger.warning("Ignoring non-string ladder override key: %r", key_str)
        return None
    parts = key_str.split("_")
    if len(parts) != 3:
        logger.warning("Ignoring malformed ladder override key: %r", key_str)
        return None
    try:
        difficulty = int(parts[0])
        num_players = int(parts[2])
    except ValueError:
        logger.warning("Ignoring malformed ladder override key: %r", key_str)
        return None

    board_type = _RUNTIME_OVERRIDE_BOARD_TYPES.get(parts[1])
    if board_type is None:
        logger.warning("Ignoring unknown board type in ladder override key: %r", key_str)
        return None

    key: LadderKey = (difficulty, board_type, num_players)
    if key not in _LADDER_TIER_CONFIGS:
        logger.warning("Ignoring unknown tier in ladder runtime overrides: %r", key_str)
        return None

    if not isinstance(overrides, dict):
        logger.warning(
            "Ignoring non-object ladder override for %r (got %s)",
            key_str,
            type(overrides).__name__,
        )
        return None

    for field in ("model_id", "heuristic_profile_id"):
        if field in overrides and not isinstance(overrides[field], str):
            logger.warning(
                "Ignoring invalid %s in ladder override for %r (got %s)",
                field,
                key_str,
                type(overrides[field]).__name__,
            )
            return None

    return key, dict(overrides)


def load_runtime_overrides() -> None:
    """Load runtime model/profile overrides from JSON file.

    This allows the training loop to promote new models without editing
    ladder_config.py. Overrides are stored in data/ladder_runtime_overrides.json.
    """
    global _RUNTIME_OVERRIDES

    with _RUNTIME_OVERRIDES_LOCK:
        try:
            _RUNTIME_OVERRIDES_PATH.lstat()
        except FileNotFoundError:
            _RUNTIME_OVERRIDES = {}
            return
        except OSError as e:
            logger.warning("Failed to access ladder runtime overrides %s: %s", _RUNTIME_OVERRIDES_PATH, e)
            _RUNTIME_OVERRIDES = {}
            return

        try:
            is_file = _RUNTIME_OVERRIDES_PATH.is_file()
        except OSError as e:
            logger.warning("Failed to access ladder runtime overrides %s: %s", _RUNTIME_OVERRIDES_PATH, e)
            _RUNTIME_OVERRIDES = {}
            return
        if not is_file:
            logger.warning("Ladder runtime overrides path is not a readable file: %s", _RUNTIME_OVERRIDES_PATH)
            _RUNTIME_OVERRIDES = {}
            return

        try:
            with _RUNTIME_OVERRIDES_PATH.open("r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            logger.warning("Failed to load ladder runtime overrides: %s", e)
            _RUNTIME_OVERRIDES = {}
            return

        if not isinstance(data, dict):
            logger.warning(
                "Failed to load ladder runtime overrides: expected JSON object, got %s",
                type(data).__name__,
            )
            _RUNTIME_OVERRIDES = {}
            return

        loaded: dict[LadderKey, dict[str, str]] = {}
        for key_str, overrides in data.items():
            parsed = _parse_runtime_override_entry(key_str, overrides)
            if parsed is not None:
                key, cleaned = parsed
                loaded[key] = cleaned
        _RUNTIME_OVERRIDES = loaded


def save_runtime_overrides() -> None:
    """Save runtime model/profile overrides to JSON file."""
    with _RUNTIME_OVERRIDES_LOCK:
        _RUNTIME_OVERRIDES_PATH.parent.mkdir(parents=True, exist_ok=True)

        # Convert keys to strings for JSON serialization
        data = {}
        for (difficulty, board_type, num_players), overrides in _RUNTIME_OVERRIDES.items():
            key_str = f"{difficulty}_{board_type.value}_{num_players}"
            data[key_str] = dict(overrides)

        with atomic_write(_RUNTIME_OVERRIDES_PATH, encoding="utf-8") as f:
            json.dump(data, f, indent=2)


def _persist_runtime_override(key: LadderKey, override: dict[str, str]) -> None:
    """Store an override and persist atomically, rolling back memory on write error."""
    with _RUNTIME_OVERRIDES_LOCK:
        had_previous = key in _RUNTIME_OVERRIDES
        previous = dict(_RUNTIME_OVERRIDES[key]) if had_previous else None
        _RUNTIME_OVERRIDES[key] = override
        try:
            save_runtime_overrides()
        except BaseException:
            if had_previous and previous is not None:
                _RUNTIME_OVERRIDES[key] = previous
            else:
                _RUNTIME_OVERRIDES.pop(key, None)
            raise


def update_tier_model(
    difficulty: int,
    board_type: BoardType,
    num_players: int,
    model_id: str,
    heuristic_profile_id: str | None = None,
) -> bool:
    """Update the model used for a specific difficulty tier at runtime.

    This stores the override in a JSON file that is loaded on startup.
    The override takes precedence over the hardcoded defaults.

    Args:
        difficulty: Difficulty level (1-10)
        board_type: Board type enum
        num_players: Number of players
        model_id: New model ID to use (e.g., "ringrift_v6_sq8_2p")
        heuristic_profile_id: Optional new heuristic profile ID

    Returns:
        True if successful, False otherwise
    """
    key: LadderKey = (difficulty, board_type, num_players)

    # Verify the tier exists in base config
    if key not in _LADDER_TIER_CONFIGS:
        return False

    # Preserve existing runtime override fields (such as heuristic_profile_id)
    # when promoting a new model without an explicit heuristic override.
    with _RUNTIME_OVERRIDES_LOCK:
        override = dict(_RUNTIME_OVERRIDES.get(key, {}))
        override["model_id"] = model_id
        if heuristic_profile_id:
            override["heuristic_profile_id"] = heuristic_profile_id
        _persist_runtime_override(key, override)

    return True


def get_effective_ladder_config(
    difficulty: int,
    board_type: BoardType,
    num_players: int,
) -> LadderTierConfig:
    """Get ladder config with runtime overrides applied.

    This is the preferred way to get ladder config in production code,
    as it respects runtime model promotions from the training loop.
    """
    key: LadderKey = (difficulty, board_type, num_players)

    # Get base config
    base_config = get_ladder_tier_config(difficulty, board_type, num_players)

    # Check for runtime overrides
    with _RUNTIME_OVERRIDES_LOCK:
        overrides = dict(_RUNTIME_OVERRIDES[key]) if key in _RUNTIME_OVERRIDES else None

    if overrides is not None:
        # Everything the override doesn't name stays as it is.
        return replace(
            base_config,
            model_id=overrides.get("model_id", base_config.model_id),
            heuristic_profile_id=overrides.get(
                "heuristic_profile_id", base_config.heuristic_profile_id
            ),
            notes=base_config.notes + " [runtime override]",
        )

    return base_config


def get_all_runtime_overrides() -> dict[str, dict[str, str]]:
    """Get all current runtime overrides for debugging/display."""
    with _RUNTIME_OVERRIDES_LOCK:
        result = {}
        for (difficulty, board_type, num_players), overrides in _RUNTIME_OVERRIDES.items():
            key_str = f"D{difficulty}_{board_type.value}_{num_players}p"
            result[key_str] = dict(overrides)
        return result


def update_tier_heuristic_profile(
    difficulty: int,
    board_type: BoardType,
    num_players: int,
    heuristic_profile_id: str,
) -> bool:
    """Update just the heuristic profile for a specific difficulty tier.

    This is used by CMAES auto-optimization to promote new heuristic weights
    without affecting the neural network model assignment.

    Args:
        difficulty: Difficulty level (1-10)
        board_type: Board type enum
        num_players: Number of players
        heuristic_profile_id: New heuristic profile ID (e.g., "heuristic_v2_sq8_2p")

    Returns:
        True if successful, False otherwise
    """
    key: LadderKey = (difficulty, board_type, num_players)

    # Verify the tier exists in base config
    if key not in _LADDER_TIER_CONFIGS:
        return False

    # Copy existing override under lock before mutating so concurrent updates
    # serialize cleanly and a failed write leaves memory intact.
    with _RUNTIME_OVERRIDES_LOCK:
        updated = dict(_RUNTIME_OVERRIDES.get(key, {}))
        updated["heuristic_profile_id"] = heuristic_profile_id
        _persist_runtime_override(key, updated)

    return True


def get_heuristic_tiers(board_type: BoardType, num_players: int) -> list[int]:
    """Get difficulty tiers that use heuristic evaluation for a board/player config.

    These are tiers D2-D5 which rely on heuristic weights (with or without NN).
    """
    heuristic_difficulties = []
    for difficulty in range(2, 6):  # D2-D5 use heuristics
        key = (difficulty, board_type, num_players)
        if key in _LADDER_TIER_CONFIGS:
            heuristic_difficulties.append(difficulty)
    return heuristic_difficulties


# Load overrides on module import
load_runtime_overrides()
