"""NNUE-based Search AI implementations.

This module provides AI classes that combine NNUE models with various search
algorithms (Gumbel MCTS, MCTS, BRS, MaxN). These allow NNUE to be used in
the same way as standard neural network models for Elo evaluation.

The key insight is that NNUE models (especially those with policy heads)
can replace CNN models in search algorithms, providing different
speed/accuracy tradeoffs.

Usage:
    from app.ai.nnue_search_ai import NNUEGumbelAI

    ai = NNUEGumbelAI(player_number=1, config=AIConfig(difficulty=8))
    move = ai.select_move(game_state)

December 2025: Created for Unified AI Evaluation Architecture.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from app.ai.base import BaseAI
from app.ai.nnue_adapter import NNUEMCTSAdapter
from app.ai.turn_budget import active_deadline
from app.models import AIConfig, BoardType, GameState, Move

if TYPE_CHECKING:
    from app.rules.mutable_state import MutableGameState

logger = logging.getLogger(__name__)


# =============================================================================
# NNUE Model Discovery
# =============================================================================


def _as_board_type(board_type: BoardType | str) -> BoardType:
    """Accept a BoardType or its string value / name."""
    if isinstance(board_type, BoardType):
        return board_type
    text = str(board_type).strip().lower()
    if text == "hex":
        return BoardType.HEXAGONAL
    for bt in BoardType:
        if text in (str(bt.value).lower(), bt.name.lower()):
            return bt
    raise ValueError(f"Unknown board type: {board_type!r}")


def find_nnue_model(board_type: BoardType | str, num_players: int) -> Path | None:
    """Find the canonical NNUE model for a board/player configuration.

    The checkpoints live in ``models/nnue`` as ``nnue_{board}_{n}p.pt`` (the
    path ``app.ai.nnue.get_nnue_model_path`` and the Minimax NNUE baseline
    use); ``nnue_canonical_{board}_{n}p.pt`` is a symlink alias to it.

    (An earlier version imported ``find_canonical_model_path`` from
    ``app.models.discovery``; that function never existed there, so every
    NNUE search player failed on its first move.)

    Args:
        board_type: Board type (enum or string)
        num_players: Number of players

    Returns:
        Path to the NNUE model if found, None otherwise
    """
    from app.ai.nnue import get_nnue_model_path

    bt = _as_board_type(board_type)
    primary = get_nnue_model_path(bt, num_players)
    candidates = [
        primary,
        primary.parent / f"nnue_canonical_{bt.value}_{num_players}p.pt",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def get_nnue_adapter(
    board_type: BoardType,
    num_players: int,
    model_path: str | Path | None = None,
) -> NNUEMCTSAdapter:
    """Get or create an NNUE adapter (value + derived policy) for search.

    The checkpoint is loaded through the verified loader in ``app.ai.nnue``
    (digest/permission check, board and seat checks, multi-player output
    layers folded into one value). ``UnifiedModelLoader`` is not used: it
    rejects the shipped 3p/4p checkpoints. Value-only NNUE is supported;
    the policy is derived from child-position values.

    Args:
        board_type: Board type
        num_players: Number of players
        model_path: Optional explicit model path

    Returns:
        NNUE adapter ready for search

    Raises:
        FileNotFoundError: If no NNUE model is found
        ValueError: If the checkpoint is blocked, corrupt or for another board
    """
    board_type = _as_board_type(board_type)
    path = _resolve_model_path(board_type, num_players, model_path)
    return _NNUEValueAdapter(
        nnue_model=_load_verified_nnue(path, board_type, num_players),
        board_type=board_type,
        num_players=num_players,
    )


def _load_verified_nnue(path: str | Path, board_type: BoardType, num_players: int):
    """Load a single-output NNUE value network on CPU with integrity checks."""
    from app.ai import nnue as nnue_mod

    path = Path(path)
    digest = nnue_mod.checkpoint_digest(path)
    if not digest:
        raise FileNotFoundError(f"NNUE model not found at {path}")
    # Raises ValueError on a blocked, mismatching or corrupt checkpoint:
    # that must surface, not turn into a silent heuristic player.
    model = nnue_mod._read_verified_nnue(path, board_type, num_players, digest)
    model.eval()
    return model


def _resolve_model_path(
    board_type: BoardType, num_players: int, model_path: str | Path | None
) -> Path:
    """Explicit path (must exist) or the discovered canonical model."""
    if model_path is not None:
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"NNUE model not found at {path}")
        return path
    found = find_nnue_model(board_type, num_players)
    if found is None:
        raise FileNotFoundError(
            f"No NNUE model found for {board_type.value} {num_players}p. "
            "Train an NNUE model or specify model_path explicitly."
        )
    return found


class _NNUEValueAdapter(NNUEMCTSAdapter):
    """NNUEMCTSAdapter that the current search code can actually consume.

    Three things in ``NNUEMCTSAdapter`` no longer match the callers:

    * ``_derive_policies`` calls ``GameEngine.get_legal_moves``, which no
      longer exists (``get_valid_moves(state, player)`` replaced it).
    * The policy rows are logits clipped to [-10, 10]; ``legal_priors``
      (used by MCTSAI and GumbelMCTSAI) requires probabilities in [0, 1] and
      rejects anything else as ``neural_inference_failed``, which silently
      turned the NNUE policy into a uniform prior.
    * ``get_action_encoder`` returns None for hex boards; the hex policy
      layout is the one in ``canonical_move_encoding``.

    Same idea as before (softmax over child-value advantages of the legal
    moves), with the layout and probabilities the callers expect.
    ``batches`` counts evaluate_batch calls.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.batches = 0
        self._policy_size = int(getattr(self._action_encoder, "policy_size", 0)) or (
            self._fallback_policy_size()
        )

    def _fallback_policy_size(self) -> int:
        from app.ai.neural_net import get_policy_size_for_board

        return get_policy_size_for_board(self.board_type)

    def _get_action_encoder(self):
        if self.board_type in (BoardType.HEX8, BoardType.HEXAGONAL):
            from app.ai.canonical_move_encoding import get_encoder_for_board

            return get_encoder_for_board(self.board_type)
        return super()._get_action_encoder()

    @staticmethod
    def _legal_moves(state: GameState) -> list[Move]:
        from app.game_engine import GameEngine

        return GameEngine.get_valid_moves(state, state.current_player)

    def evaluate_batch(
        self,
        states: list[GameState],
        value_head: int | None = None,
    ) -> tuple[list[float], np.ndarray]:
        self.batches += 1
        return super().evaluate_batch(states, value_head)

    def _derive_policies(
        self,
        states: list[GameState],
        parent_values: list[float],
        value_head: int | None = None,
    ) -> np.ndarray:
        from app.game_engine import GameEngine

        cfg = self.config
        size = self._policy_size
        policies = np.zeros((len(states), size), dtype=np.float32)

        for row, (state, parent_value) in enumerate(zip(states, parent_values, strict=False)):
            child_states: list[GameState] = []
            slots: list[int] = []
            for move in self._legal_moves(state):
                try:
                    child = GameEngine.apply_move(state, move)
                except (ValueError, RuntimeError) as e:
                    logger.debug(f"Skipping invalid move: {e}")
                    continue
                idx = self._action_encoder.encode_move(move, state.board)
                if idx is not None and 0 <= idx < size:
                    child_states.append(child)
                    slots.append(idx)
            if not child_states:
                policies[row, :] = 1.0 / size  # no encodable move: no information
                continue
            # Score children from the mover's seat (the parent value is the
            # mover's); a child's own side to move may be the next player.
            child_values = self._evaluate_values(
                child_states,
                state.current_player if value_head is None else value_head,
            )
            temperature = cfg.temperature if cfg.temperature > 0 else 1.0
            logits = np.clip(
                (np.asarray(child_values, dtype=np.float64) - parent_value) / temperature,
                cfg.min_logit,
                cfg.max_logit,
            )
            probs = np.exp(logits - logits.max())
            prob_sum = float(probs.sum())
            if prob_sum > 0.0 and np.isfinite(prob_sum):
                probs /= prob_sum
            else:
                logger.warning("NNUE child values are not finite; using a uniform prior")
                probs = np.full(len(slots), 1.0 / len(slots), dtype=np.float64)
            for idx, prob in zip(slots, probs, strict=True):
                policies[row, idx] += prob  # moves sharing an index share its mass
        return policies

    def get_policy_logits(self, game_state: GameState) -> dict[Move, float]:
        _, policies = self.evaluate_batch([game_state])
        out: dict[Move, float] = {}
        for move in self._legal_moves(game_state):
            idx = self._action_encoder.encode_move(move, game_state.board)
            ok = idx is not None and 0 <= idx < policies.shape[1]
            out[move] = float(np.log(max(policies[0, idx], 1e-10))) if ok else 0.0
        return out


class NNUEScorer:
    """Per-player scores from a verified single-output NNUE value network.

    Used by the MaxN and BRS wrappers. The network is loaded with the same
    integrity checks as the Minimax NNUE baseline (``app.ai.nnue``); the
    multi-player output layer of 3p/4p checkpoints is folded into one value
    there, so the value for seat ``p`` is obtained by encoding the position
    from seat ``p``'s perspective.

    ``forward_calls`` / ``rows_scored`` count real network use.
    """

    SCALE = 100.0  # heuristic-score range used by MaxNAI / BRSAI

    def __init__(self, model_path: str | Path, board_type: BoardType, num_players: int):
        path = Path(model_path)
        self.model = _load_verified_nnue(path, board_type, num_players)
        self.model_path = path
        self.board_type = board_type
        self.num_players = num_players
        self.forward_calls = 0
        self.rows_scored = 0

    def scores(self, state: GameState, players: list[int]) -> dict[int, float]:
        """Value of ``state`` for each seat in ``players`` (heuristic scale)."""
        if not players:
            return {}
        import torch

        from app.ai.nnue import extract_features_from_gamestate

        feats = np.stack(
            [extract_features_from_gamestate(state, p) for p in players], axis=0
        )
        with torch.no_grad():
            out = self.model(torch.from_numpy(feats).float())
        self.forward_calls += 1
        self.rows_scored += len(players)
        vals = out.reshape(len(players), -1)[:, 0].tolist()
        for v in vals:
            if not -1.0 <= v <= 1.0:
                raise ValueError("Invalid NNUE tanh output")
        return {p: float(v) * self.SCALE for p, v in zip(players, vals, strict=True)}


def _make_nnue_maxn(player_number: int, config: AIConfig, scorer: NNUEScorer | None):
    from app.ai.maxn_ai import MaxNAI

    if scorer is None:
        return MaxNAI(player_number, config.model_copy(update={"use_neural_net": False}))

    class _NNUEMaxN(MaxNAI):
        """MaxNAI whose leaf evaluation is the NNUE value of every seat."""

        def _ensure_nn_initialized(self) -> bool:
            return True

        def _evaluate_all_players_nn(self, state: MutableGameState) -> dict[int, float] | None:
            immutable = state.to_immutable()
            n = self._num_players or len(immutable.players)
            return scorer.scores(immutable, list(range(1, n + 1)))

    ai = _NNUEMaxN(player_number, config)
    ai.use_neural_net = True
    ai._nn_initialized = True
    return ai


def _make_nnue_brs(player_number: int, config: AIConfig, scorer: NNUEScorer | None):
    from app.ai.maxn_ai import BRSAI

    if scorer is None:
        return BRSAI(player_number, config.model_copy(update={"use_neural_net": False}))

    class _NNUEBRS(BRSAI):
        """BRSAI whose leaf evaluation is the NNUE value for this seat."""

        def _ensure_nn_initialized(self) -> bool:
            return True

        def _evaluate_for_me_nn(self, state: MutableGameState) -> float | None:
            immutable = state.to_immutable()
            return scorer.scores(immutable, [self.player_number])[self.player_number]

    ai = _NNUEBRS(player_number, config)
    ai.use_neural_net = True
    ai._nn_initialized = True
    return ai


# =============================================================================
# Shared base
# =============================================================================


class _NNUESearchBase(BaseAI):
    """Common board/seat resolution, model loading and fallback handling.

    The board type and the number of seats are taken from the first game
    state the AI sees (the game is the truth); constructor values are only
    used to look the model up early. If the state differs from what was
    initialised, the search is rebuilt for the new board/seat count.

    A missing model follows the documented fallback: a warning and a
    heuristic search (``using_heuristic_fallback`` is True). Pass
    ``strict=True`` to raise ``FileNotFoundError`` instead. A model that
    exists but is blocked, corrupt or for another board raises.
    """

    MIN_PLAYERS = 2

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        board_type: BoardType | str | None = None,
        num_players: int | None = None,
        model_path: str | Path | None = None,
        strict: bool = False,
    ):
        super().__init__(player_number, config)
        self._board_type: BoardType | None = (
            _as_board_type(board_type) if board_type is not None else None
        )
        self._num_players: int | None = num_players
        self._model_path = model_path
        self._strict = strict
        self._nnue_adapter = None
        self._init_key: tuple[BoardType, int] | None = None
        self.using_heuristic_fallback = False
        # Fail at construction when the target is already known and its
        # weights are missing (explicit path, or board and seats given).
        if model_path is not None or (self._board_type is not None and num_players):
            self._check_model_available()

    # -- model availability -------------------------------------------------

    def _check_model_available(self) -> None:
        try:
            _resolve_model_path(
                self._board_type or BoardType.SQUARE8,
                self._num_players or self.MIN_PLAYERS,
                self._model_path,
            )
        except FileNotFoundError:
            if self._strict:
                raise
            logger.warning(
                "%s: NNUE model not found for %s %sp; will use heuristic fallback",
                self.AI_NAME,
                self._board_type.value if self._board_type else "?",
                self._num_players,
            )

    def _resolve_target(self, game_state: GameState) -> tuple[BoardType, int]:
        board = getattr(game_state, "board", None)
        if board is not None and getattr(board, "type", None) is not None:
            self._board_type = _as_board_type(board.type)
        elif self._board_type is None:
            self._board_type = BoardType.SQUARE8
        players = getattr(game_state, "players", None)
        if players:
            self._num_players = len(players)
        elif self._num_players is None:
            self._num_players = self.MIN_PLAYERS
        return self._board_type, self._num_players

    def _ensure_initialized(self, game_state: GameState) -> None:
        key = self._resolve_target(game_state)
        if self._init_key == key:
            return
        board_type, num_players = key
        # Build the complete replacement first; nothing on ``self`` changes
        # until it is whole, so a failed rebuild (corrupt checkpoint, strict
        # missing file, ...) leaves the previous engine and its key intact.
        fallback = False
        try:
            parts = self._build(board_type, num_players)
        except FileNotFoundError:
            if self._strict:
                raise
            logger.warning(
                "%s: NNUE model not found for %s %sp; falling back to heuristic",
                self.AI_NAME,
                board_type.value,
                num_players,
            )
            fallback = True
            parts = self._build_fallback(board_type, num_players)
        # Publish engine, adapter, flag and key together.
        for name, value in parts.items():
            setattr(self, name, value)
        self.using_heuristic_fallback = fallback
        self._init_key = key

    def _build(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        """Return the complete engine attributes; must not mutate ``self``."""
        raise NotImplementedError

    def _build_fallback(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        """Return the heuristic-fallback attributes; must not mutate ``self``."""
        raise NotImplementedError

    def _heuristic(self):
        from app.ai.heuristic_ai import HeuristicAI

        return HeuristicAI(self.player_number, self.config)

    def _limits(self, started: float) -> dict[str, Any]:
        """Config for the engine that searches: the think time left since ``started``."""
        think = self.config.think_time
        if think:
            think = max(1, int(think - 1000 * (time.monotonic() - started)))
        return {"think_time": think}

    def _choose(self, engine: BaseAI, game_state: GameState, started: float) -> Move | None:
        """``engine``'s move, held to this player's moves and time.

        The engine keeps the config it was built with, and turn_guard sets both
        the allowed moves and the time that is left on this player only.
        """
        built_with = engine.config
        engine.config = built_with.model_copy(update=self._limits(started))
        engine.root_choice = self.root_choice
        try:
            return engine.select_move(game_state)
        finally:
            engine.config, engine.root_choice = built_with, None

    def evaluate_position(self, game_state: GameState) -> float:
        """Evaluate position using NNUE (heuristic if running on fallback)."""
        self._ensure_initialized(game_state)

        if self._nnue_adapter is None:
            return self._heuristic().evaluate_position(game_state)

        values, _ = self._nnue_adapter.evaluate_batch(
            [game_state], value_head=self.player_number
        )
        return float(values[0]) if values is not None and len(values) > 0 else 0.0


# =============================================================================
# NNUE + Gumbel MCTS
# =============================================================================


class NNUEGumbelAI(_NNUESearchBase):
    """NNUE-powered Gumbel MCTS AI.

    Combines NNUE evaluation (value + optional policy) with Gumbel MCTS
    search. This allows NNUE models to be used for high-quality move
    selection with the same interface as CNN-based Gumbel MCTS.

    The NNUE model can be:
    - Value-only: Policy is derived from position evaluations (slower)
    - With policy head: Uses native policy (faster, recommended)

    Attributes:
        _nnue_adapter: The NNUE adapter providing evaluate_batch interface
        _gumbel_ai: The underlying GumbelMCTSAI using the adapter
    """

    AI_NAME = "NNUE_GUMBEL"
    AI_VERSION = "1.1.0"

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        board_type: BoardType | str | None = None,
        num_players: int | None = None,
        model_path: str | Path | None = None,
        strict: bool = False,
    ):
        """Initialize NNUE Gumbel AI.

        Args:
            player_number: Player number (1-indexed)
            config: AI configuration
            board_type: Board type (taken from the game state if None)
            num_players: Number of players (taken from the game state if None)
            model_path: Optional explicit NNUE model path
            strict: Raise FileNotFoundError instead of using the heuristic
                fallback when no model exists
        """
        super().__init__(player_number, config, board_type, num_players, model_path, strict)
        self._gumbel_ai = None

    def _build(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        adapter = get_nnue_adapter(
            board_type=board_type,
            num_players=num_players,
            model_path=self._model_path,
        )

        from app.ai.gumbel_mcts_ai import GumbelMCTSAI

        budget = self._get_simulation_budget()
        inner_config = self.config.model_copy(
            update={
                "gumbel_simulation_budget": budget,
                "gumbel_num_sampled_actions": max(2, min(16, budget // 10)),
                "num_players": max(2, min(4, num_players)),
                "use_gpu_tree": False,
            }
        )
        gumbel = GumbelMCTSAI(
            self.player_number,
            inner_config,
            board_type,
            neural_net=adapter,
        )

        logger.info(
            f"NNUEGumbelAI initialized: {board_type.value} {num_players}p, "
            f"budget={budget}, adapter={type(adapter).__name__}"
        )
        return {"_nnue_adapter": adapter, "_gumbel_ai": gumbel}

    def _build_fallback(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        return {"_nnue_adapter": None, "_gumbel_ai": None}

    def _get_simulation_budget(self) -> int:
        """Get simulation budget based on config."""
        from app.ai.gumbel_common import (
            GUMBEL_BUDGET_QUALITY,
            GUMBEL_BUDGET_STANDARD,
            GUMBEL_BUDGET_THROUGHPUT,
        )

        difficulty = getattr(self.config, "difficulty", 5)

        if difficulty >= 9:
            return GUMBEL_BUDGET_QUALITY
        elif difficulty >= 7:
            return GUMBEL_BUDGET_STANDARD
        else:
            return GUMBEL_BUDGET_THROUGHPUT

    def select_move(self, game_state: GameState) -> Move:
        """Select the best move using NNUE + Gumbel MCTS."""
        started = time.monotonic()
        self._ensure_initialized(game_state)
        return self._choose(self._gumbel_ai or self._heuristic(), game_state, started)

    def _limits(self, started: float) -> dict[str, Any]:
        # Gumbel search counts simulations; only hard_deadline_ms stops it on time.
        update = super()._limits(started)
        limits = [self.config.hard_deadline_ms, update["think_time"] or None]
        if (cutoff := active_deadline()) is not None:
            limits.append(max(1, int(1000 * (cutoff - time.monotonic()))))
        update["hard_deadline_ms"] = min((ms for ms in limits if ms is not None), default=None)
        return update

    def select_move_with_details(
        self, game_state: GameState
    ) -> tuple[Move, dict[str, Any]]:
        """Select move with detailed search information."""
        self._ensure_initialized(game_state)

        if self._gumbel_ai is None:
            move = self.select_move(game_state)
            return move, {"fallback": True}

        if hasattr(self._gumbel_ai, "select_move_with_details"):
            return self._gumbel_ai.select_move_with_details(game_state)

        move = self._gumbel_ai.select_move(game_state)
        return move, {
            "fallback": False,
            "has_nnue": self._nnue_adapter is not None,
            "board_type": self._board_type.value if self._board_type else None,
            "simulation_budget": getattr(self._gumbel_ai, "simulation_budget", None),
        }


# =============================================================================
# NNUE + Standard MCTS
# =============================================================================


class NNUEMCTSAI(_NNUESearchBase):
    """NNUE-powered standard MCTS AI.

    Uses NNUE for position evaluation within MCTS tree search. The search is
    wall-clock limited (``config.think_time``).
    """

    AI_NAME = "NNUE_MCTS"
    AI_VERSION = "1.1.0"

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        board_type: BoardType | str | None = None,
        num_players: int | None = None,
        model_path: str | Path | None = None,
        strict: bool = False,
    ):
        super().__init__(player_number, config, board_type, num_players, model_path, strict)
        self._mcts_ai = None

    def _build(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        adapter = get_nnue_adapter(
            board_type=board_type,
            num_players=num_players,
            model_path=self._model_path,
        )

        from app.ai.mcts_ai import MCTSAI

        # use_neural_net=False keeps MCTSAI from loading its CNN; the NNUE
        # adapter is installed as its evaluator below.
        inner_config = self.config.model_copy(update={"use_neural_net": False})
        mcts = MCTSAI(self.player_number, inner_config)
        mcts.neural_net = adapter
        return {"_nnue_adapter": adapter, "_mcts_ai": mcts}

    def _build_fallback(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        from app.ai.mcts_ai import MCTSAI

        mcts = MCTSAI(
            self.player_number, self.config.model_copy(update={"use_neural_net": False})
        )
        return {"_nnue_adapter": None, "_mcts_ai": mcts}

    def select_move(self, game_state: GameState) -> Move:
        started = time.monotonic()
        self._ensure_initialized(game_state)
        return self._choose(self._mcts_ai, game_state, started)


# =============================================================================
# NNUE + Best Reply Search (Multiplayer)
# =============================================================================


class NNUEBRSAI(_NNUESearchBase):
    """NNUE-powered Best Reply Search AI for multiplayer games.

    BRS is faster than MaxN but less accurate. Good for 3-4 player games
    where computational budget is limited. It also runs on 2-player games
    (with the 2-player model). Wall-clock limited (``config.think_time``).
    """

    AI_NAME = "NNUE_BRS"
    AI_VERSION = "1.1.0"

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        board_type: BoardType | str | None = None,
        num_players: int | None = None,
        model_path: str | Path | None = None,
        strict: bool = False,
    ):
        super().__init__(player_number, config, board_type, num_players, model_path, strict)
        self._brs_ai = None
        self._scorer: NNUEScorer | None = None

    def _build(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        path = _resolve_model_path(board_type, num_players, self._model_path)
        scorer = NNUEScorer(path, board_type, num_players)
        engine = _make_nnue_brs(self.player_number, self.config, scorer)
        return {"_scorer": scorer, "_brs_ai": engine}

    def _build_fallback(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        engine = _make_nnue_brs(self.player_number, self.config, None)
        return {"_scorer": None, "_brs_ai": engine}

    def evaluate_position(self, game_state: GameState) -> float:
        self._ensure_initialized(game_state)
        if self._scorer is None:
            return self._heuristic().evaluate_position(game_state)
        return self._scorer.scores(game_state, [self.player_number])[self.player_number] / NNUEScorer.SCALE

    def select_move(self, game_state: GameState) -> Move:
        started = time.monotonic()
        self._ensure_initialized(game_state)
        return self._choose(self._brs_ai, game_state, started)


# =============================================================================
# NNUE + MaxN Search (Multiplayer)
# =============================================================================


class NNUEMaxNAI(_NNUESearchBase):
    """NNUE-powered MaxN Search AI for multiplayer games.

    MaxN is the most accurate multiplayer search but also the slowest.
    Each player maximizes their own score independently. Also runs on
    2-player games (with the 2-player model). Wall-clock limited
    (``config.think_time``); depth follows ``config.difficulty``.
    """

    AI_NAME = "NNUE_MAXN"
    AI_VERSION = "1.1.0"

    def __init__(
        self,
        player_number: int,
        config: AIConfig,
        board_type: BoardType | str | None = None,
        num_players: int | None = None,
        model_path: str | Path | None = None,
        strict: bool = False,
    ):
        super().__init__(player_number, config, board_type, num_players, model_path, strict)
        self._maxn_ai = None
        self._scorer: NNUEScorer | None = None

    def _build(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        path = _resolve_model_path(board_type, num_players, self._model_path)
        scorer = NNUEScorer(path, board_type, num_players)
        engine = _make_nnue_maxn(self.player_number, self.config, scorer)
        return {"_scorer": scorer, "_maxn_ai": engine}

    def _build_fallback(self, board_type: BoardType, num_players: int) -> dict[str, Any]:
        engine = _make_nnue_maxn(self.player_number, self.config, None)
        return {"_scorer": None, "_maxn_ai": engine}

    def evaluate_position(self, game_state: GameState) -> float:
        self._ensure_initialized(game_state)
        if self._scorer is None:
            return self._heuristic().evaluate_position(game_state)
        return self._scorer.scores(game_state, [self.player_number])[self.player_number] / NNUEScorer.SCALE

    def select_move(self, game_state: GameState) -> Move:
        started = time.monotonic()
        self._ensure_initialized(game_state)
        return self._choose(self._maxn_ai, game_state, started)
