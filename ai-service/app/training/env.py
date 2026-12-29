"""Game environment for selfplay and AI training.

This module provides the GameEnvironment class that wraps the game engine
for use in training pipelines, selfplay generation, and AI evaluation.

Key Components:
    GameEnvironment: Wraps GameEngine with training-specific features:
        - Move generation with legal move validation
        - Episode step/reset for RL-style training loops
        - Move count limits to prevent runaway games
        - Integration with heuristic evaluation

    Game Limits: Board-type-specific move count limits based on empirical
        observation (see THEORETICAL_MAX_MOVES).

    Training Presets: Canonical configurations for heuristic optimization
        (CMA-ES, GA) including multi-board and multi-start evaluation.

Usage:
    from app.training.env import GameEnvironment

    # Create environment
    env = GameEnvironment(board_type=BoardType.HEX8, num_players=2)

    # Reset to initial state
    state = env.reset()

    # Take a step
    next_state, done = env.step(move)

    # Get legal moves
    moves = env.get_legal_moves()

See Also:
    app.training.selfplay_runner: Higher-level selfplay orchestration
    app.training.train: Neural network training pipeline
"""
from __future__ import annotations

import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from app.game_engine import GameEngine
from app.models import (
    BoardType,
    GameState,
    GameStatus,
    Move,
)
from app.rules.core import get_max_game_moves
from app.rules.default_engine import DefaultRulesEngine
from app.rules.fsm import TurnFSM, get_fsm_mode
from app.rules.standard_rules import RULES_CHOICES, rules_for_new_game
from app.training.env_mixins import (
    BookkeepingMoveHandlerMixin,
    MoveGenerationMixin,
    RewardCalculatorMixin,
    TerminationHandlerMixin,
)

seed_all: Callable[[int], None] | None = None
try:
    from app.training.seed_utils import seed_all as _seed_all

    seed_all = _seed_all
except ImportError:  # pragma: no cover - torch not installed
    # seed_utils requires torch, which rules-only consumers (e.g. the
    # ringrift-env package) do not install. Seeded resets then raise below.
    seed_all = None

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------------
# Theoretical Maximum Moves by Board Type and Player Count
# -----------------------------------------------------------------------------
# These represent upper bounds on game length based on board geometry.
# A game exceeding these thresholds is anomalous and should be logged/flagged.
#
# Derivation:
# - Square8: 64 cells, 18 rings/player (2p) = 36 total rings
#   Max placements ~36, max movements ~36*10, captures reduce rings
#   Conservative estimate: 150 moves for 2p, +50 per additional player
#
# - Square19: 361 cells, 72 rings/player (2p) = 144 total rings
#   Much larger board, longer games expected
#   Conservative estimate: 800 moves for 2p, +200 per additional player
#
# - Hexagonal: 469 cells (radius 12), 96 rings/player (2p) = 192 total rings
#   Similar to Square19 scale
#   Conservative estimate: 1000 moves for 2p, +300 per additional player
#
# NOTE: With canonical recording (RR-CANON-R075), each turn generates multiple
# moves: RING_PLACEMENT/NO_PLACEMENT_ACTION, MOVEMENT/NO_MOVEMENT_ACTION,
# LINE_PROCESSING/NO_LINE_ACTION, TERRITORY_PROCESSING/NO_TERRITORY_ACTION,
# plus any captures. Typical games show ~3-5 moves per turn.
#
# Observed move counts from testing (random play, 100+ games per config):
#   - SQUARE8 2p: avg ~75, max ~100, all complete
#   - SQUARE8 3p: avg ~90, max ~120, ~95% complete (5% hit stable equilibrium)
#   - SQUARE8 4p: avg ~110, max ~150, similar stable equilibrium rate

#
# Limits below provide 2x - 3x headroom above observed maximums for completed games.
# Games reaching these limits may indicate bugs OR stable equilibria (3+ players).
# -----------------------------------------------------------------------------

# Repetition detection threshold for draw declaration.
# IMPORTANT: This MUST remain disabled (0) for RingRift!
#
# The S-invariant (S = Markers + Collapsed + Eliminated) is monotonically
# non-decreasing, which mathematically guarantees that game states cannot
# repeat. See docs/rules/INVARIANTS_AND_PARITY_FRAMEWORK.md for details.
#
# Any apparent "repetition" in the zobrist hash indicates either:
#   1. A hash collision (extremely rare for 64-bit hashes)
#   2. A bug in the zobrist hash maintenance
#   3. A rules engine bug violating the S-invariant
#
# If you observe repeated hashes, investigate as a bug rather than treating
# it as a valid draw condition.
REPETITION_THRESHOLD = int(os.getenv("RINGRIFT_REPETITION_THRESHOLD", "0"))


# Maximum move counts (individual move records, not player turns).
#
# These are the proven upper bounds on the length of any legal game
# (see app.rules.core.get_max_game_moves for the proof). A cap at or above
# the bound can never cut a legal game short, so every game ends by the
# rules with exactly one winner. Real games are far shorter (square8 2p:
# 50-300 records against a bound of 2,310), so the cap costs nothing in
# normal play; it only stops a game whose engine is broken.
THEORETICAL_MAX_MOVES: dict[BoardType, dict[int, int]] = {
    board_type: {n: get_max_game_moves(board_type, n) for n in (2, 3, 4)}
    for board_type in (
        BoardType.SQUARE8,
        BoardType.SQUARE19,
        BoardType.HEX8,
        BoardType.HEXAGONAL,
    )
}


def get_theoretical_max_moves(
    board_type: BoardType,
    num_players: int,
    rings_per_player: int | None = None,
) -> int:
    """Return the proven maximum number of move records in a legal game."""
    if isinstance(num_players, bool) or not isinstance(num_players, int) or num_players < 1:
        raise ValueError(f"num_players must be a positive int, got {num_players!r}")
    return get_max_game_moves(board_type, num_players, rings_per_player)


# Canonical default evaluation configuration for heuristic
# training (GA, CMA-ES). This configuration is intended for
# multi-board, multi-start evaluation runs using the CMA-ES
# and GA heuristic scripts under ``ai-service/scripts``.
# It serves as a single source of truth for default board
# sets and evaluation kwargs.
DEFAULT_TRAINING_EVAL_CONFIG: dict[str, Any] = {
    "boards": [
        BoardType.SQUARE8,
        BoardType.SQUARE19,
        BoardType.HEXAGONAL,
    ],
    "eval_mode": "multi-start",
    "state_pool_id": "v1",
    "games_per_eval": 16,
    # Proven maximum game length over the boards above (2-player), so no
    # evaluation game is cut short; real games end far sooner.
    "max_moves": max(
        get_max_game_moves(b, 2)
        for b in (BoardType.SQUARE8, BoardType.SQUARE19, BoardType.HEXAGONAL)
    ),
    "eval_randomness": 0.0,
    # RNG seed is supplied by calling code; see `build_training_eval_kwargs`.
}

# 2-player training preset for heuristic optimisation (CMA-ES / GA).
#
# This preset encodes the recommended "serious" 2-player training regime:
#
# - Multi-board evaluation on Square8, Square19, and Hexagonal boards.
# - Multi-start evaluation from fixed mid/late-game state pools ("v1").
# - A small amount of evaluation-time randomness to break symmetry and
#   avoid degenerate 0.5 plateaus while remaining reproducible when a
#   seed is provided.
#
# Callers that need a simple 2-player training configuration should prefer
# this preset (via `get_two_player_training_kwargs`) over re-encoding
# boards / eval_mode / state_pool_id / eval_randomness by hand.
TWO_PLAYER_TRAINING_PRESET: dict[str, Any] = {
    **DEFAULT_TRAINING_EVAL_CONFIG,
    "boards": list(DEFAULT_TRAINING_EVAL_CONFIG["boards"]),
    "eval_randomness": 0.02,
}

# Canonical heuristic evaluation mode mapping for training/soaks.
#
# Training harnesses (CMA-ES, GA, self-play soaks) should consult this
# mapping when constructing HeuristicAI instances so that:
#
# - Square8 and Hex8 use the full structural evaluator (historical behaviour).
# - Square19 and Hexagonal boards default to the lightweight evaluator
#   that omits Tier-2 structural/global features for better throughput.
TRAINING_HEURISTIC_EVAL_MODE_BY_BOARD: dict[BoardType, str] = {
    BoardType.SQUARE8: "full",
    BoardType.HEX8: "full",
    BoardType.SQUARE19: "light",
    BoardType.HEXAGONAL: "light",
}


def build_training_eval_kwargs(
    games_per_eval: int | None = None,
    eval_randomness: float | None = None,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build canonical kwargs for heuristic training evaluation.

    This helper centralises defaults for multi-board, multi-start
    heuristic evaluation, returning a dict that can be splatted into
    calls such as ``evaluate_fitness_over_boards(...)`` and
    higher-level GA / CMA-ES harnesses.

    It is not a mandatory API; scripts may construct kwargs manually,
    but should keep semantics aligned with DEFAULT_TRAINING_EVAL_CONFIG
    to ensure comparable results across runs.
    """
    cfg: dict[str, Any] = dict(DEFAULT_TRAINING_EVAL_CONFIG)
    cfg["boards"] = list(DEFAULT_TRAINING_EVAL_CONFIG["boards"])
    if games_per_eval is not None:
        cfg["games_per_eval"] = games_per_eval
    if eval_randomness is not None:
        cfg["eval_randomness"] = eval_randomness
    # Always thread the seed explicitly so callers can control reproducibility.
    cfg["seed"] = seed
    return cfg


def get_two_player_training_kwargs(
    games_per_eval: int,
    seed: int,
) -> dict[str, Any]:
    """Return canonical kwargs for 2-player heuristic training evaluation.

    The returned dict is suitable for splatting into
    :func:`evaluate_fitness_over_boards` and related helpers. It encodes the
    recommended 2-player CMA-ES / GA configuration:

    - multi-board evaluation over Square8, Square19, and Hexagonal boards;
    - ``eval_mode='multi-start'`` from the ``'v1'`` mid/late-game pools; and
    - a small, non-zero ``eval_randomness`` for symmetry breaking.

    Callers remain free to override any of the keys (for example,
    ``eval_mode`` or ``eval_randomness``) after calling this helper.
    """
    cfg: dict[str, Any] = dict(TWO_PLAYER_TRAINING_PRESET)
    cfg["boards"] = list(TWO_PLAYER_TRAINING_PRESET["boards"])
    cfg["games_per_eval"] = games_per_eval
    cfg["seed"] = seed
    return cfg


@dataclass
class TrainingEnvConfig:
    """Configuration for the canonical RingRift training environment.

    This dataclass captures the knobs that must be kept stable across
    training, evaluation, and tournament tooling. It is intentionally
    small and versioned via code rather than ad-hoc keyword arguments.

    Attributes
    ----------
    board_type:
        Logical board geometry. The calibration environment uses
        ``BoardType.SQUARE8``.
    num_players:
        Number of active players (2–4). The calibration environment
        uses 2-player games.
    max_moves:
        Hard upper bound on episode length. When ``None`` a sensible
        default is chosen for the given board/player combination
        (see :func:`get_theoretical_max_moves`). Hitting this limit
        is treated as a host-level cutoff and surfaced as the
        ``"max_moves"`` victory_reason in ``info``. A lower value is raised
        to the proven maximum game length unless ``allow_early_cutoff``.
    allow_early_cutoff:
        Keep a ``max_moves`` below the proven maximum on purpose, for short
        checks whose cut-off games are not results.
    reward_mode:
        Reward shaping mode used by :meth:`RingRiftEnv.step`:

        * ``"terminal"`` – +1 / −1 / 0 only at terminal states.
        * ``"shaped"`` – delegates to ``calculate_outcome`` from
          :mod:`app.training.generate_data` at terminal states.

        Non-terminal steps always return reward 0.0.
    seed:
        Optional default RNG seed. If set, :meth:`RingRiftEnv.reset`
        will seed all supported RNGs via :func:`seed_all` whenever it
        is called without an explicit ``seed`` argument.
    use_default_rules_engine:
        When True (default) the environment applies moves via
        :class:`app.rules.default_engine.DefaultRulesEngine`, which
        in turn delegates to :class:`app.game_engine.GameEngine` while
        running optional shadow contracts. When False, the environment
        falls back to calling :func:`GameEngine.apply_move` directly.
    rules:
        ``classic`` (default), or ``standard`` or ``sudden-death`` for the rules that new
        games have had since 28 December 2026 (:mod:`app.rules.standard_rules`).
    """

    board_type: BoardType = BoardType.SQUARE8
    num_players: int = 2
    max_moves: int | None = None
    reward_mode: Literal["terminal", "shaped"] = "terminal"
    seed: int | None = None
    use_default_rules_engine: bool = True
    # Experimental overrides for ablation studies
    rings_per_player: int | None = None  # Override default rings per player
    lps_rounds_required: int = 3  # LPS victory threshold (default: 3 consecutive rounds)
    allow_early_cutoff: bool = False
    rules: str = "classic"

    def __post_init__(self) -> None:
        if self.rules not in RULES_CHOICES:
            raise ValueError(f"rules must be one of {', '.join(RULES_CHOICES)}, got {self.rules!r}")
        if isinstance(self.num_players, bool) or not isinstance(self.num_players, int) or not (2 <= self.num_players <= 4):
            raise ValueError(f"num_players must be in [2, 4], got {self.num_players!r}")
        if self.max_moves is not None and (
            isinstance(self.max_moves, bool) or not isinstance(self.max_moves, int) or self.max_moves <= 0
        ):
            raise ValueError(f"max_moves must be a positive int, got {self.max_moves!r}")
        if self.reward_mode not in {"terminal", "shaped"}:
            raise ValueError(
                f"reward_mode must be 'terminal' or 'shaped', got {self.reward_mode!r}"
            )
        if self.rings_per_player is not None and (
            isinstance(self.rings_per_player, bool)
            or not isinstance(self.rings_per_player, int)
            or self.rings_per_player <= 0
        ):
            raise ValueError(
                f"rings_per_player must be a positive int, got {self.rings_per_player!r}"
            )
        if (
            isinstance(self.lps_rounds_required, bool)
            or not isinstance(self.lps_rounds_required, int)
            or self.lps_rounds_required <= 0
        ):
            raise ValueError(
                f"lps_rounds_required must be a positive int, got {self.lps_rounds_required!r}"
            )


def make_env(config: TrainingEnvConfig | None = None) -> RingRiftEnv:
    """Construct the canonical RingRift training environment.

    This helper centralises how environments are created so that all
    callers (self-play generators, evaluation scripts, tournaments,
    and future RL loops) share a single, well-documented interface.

    Callers should prefer this factory over instantiating
    :class:`RingRiftEnv` directly.

    Parameters
    ----------
    config:
        :class:`TrainingEnvConfig` specifying board geometry,
        player count, reward mode, and move budget. When ``None``
        the calibration configuration for 2-player square8 is used.

    Returns
    -------
    RingRiftEnv
        A freshly constructed environment instance.
    """
    if config is None:
        config = TrainingEnvConfig()

    # Derive a concrete max_moves bound.
    if config.max_moves is not None:
        max_moves = config.max_moves
    else:
        # Fall back to the theoretical limit for the given board / player count / rules.
        rules_options = rules_for_new_game(config.board_type, config.num_players, config.rules)
        max_moves = get_theoretical_max_moves(
            config.board_type,
            config.num_players,
            rules_options.get("ringsPerPlayer"),
        )

    return RingRiftEnv(
        board_type=config.board_type,
        max_moves=max_moves,
        reward_on=config.reward_mode,
        num_players=config.num_players,
        default_seed=config.seed,
        use_default_rules_engine=config.use_default_rules_engine,
        rings_per_player=config.rings_per_player,
        lps_rounds_required=config.lps_rounds_required,
        allow_early_cutoff=config.allow_early_cutoff,
        rules=config.rules,
    )


class RingRiftEnv(
    BookkeepingMoveHandlerMixin,
    MoveGenerationMixin,
    RewardCalculatorMixin,
    TerminationHandlerMixin,
):
    """Canonical training environment for RingRift AI (gym-like API).

    This environment wraps the Python rules engine and exposes a small,
    stable surface suitable for training loops, evaluation harnesses,
    and tournament tooling.

    Core semantics
    --------------

    * **Observation**
        The observation returned from :meth:`reset` and
        :meth:`step` is a :class:`GameState` instance mirroring the
        shared TypeScript ``GameState`` type (see ``app.models``).

        Callers are expected to convert this to tensors using the
        existing encoders in :mod:`app.training.encoding` and
        :mod:`app.training.heuristic_features` rather than inventing
        new representations.

    * **Action**
        :meth:`step` accepts a fully-specified :class:`Move` object.
        When integrating with neural-network policies, actions should
        be encoded/decoded using the existing policy-head encoders
        (for example :meth:`NeuralNetAI.encode_move` and the helpers
        in :mod:`app.training.encoding`). The environment itself does
        not define a new integer action space.

    * **Reward**
        By default (``reward_on='terminal'``) the reward is:

        * +1.0 for a win for the player who just moved,
        * −1.0 for a loss for that player,
        * 0.0 for a draw/structural stalemate/max-moves cutoff.

        Rewards are only emitted when ``done`` is ``True``; all
        intermediate steps return 0.0. When ``reward_on='shaped'``,
        the terminal reward is delegated to
        :func:`app.training.generate_data.calculate_outcome`.

    * **Termination and info**
        ``done`` is ``True`` when either the underlying GameState
        becomes non-ACTIVE (the rules engine has finished the game)
        or the environment's ``max_moves`` budget is reached.

        When ``done`` is ``True`` the ``info`` mapping contains at
        least:

        * ``'winner'`` – winning player number or ``None``.
        * ``'victory_reason'`` – canonical result string, one of:

          ``'ring_elimination'``, ``'territory_control'``,
          ``'last_player_standing'``, ``'structural_stalemate'``,
          ``'max_moves'``, or ``'unknown'``.

        * ``'rings_eliminated'`` – mapping from causing player
          number to the number of rings they have eliminated.
        * ``'territory_spaces'`` – mapping from player number to
          their ``territory_spaces`` counter.
        * ``'moves_played'`` – total number of moves in the episode.

        The ``info`` dict always contains ``'move_count'`` with the
        current move index; additional keys may be added in future
        but existing keys are kept stable.

    See also
    --------
    ``docs/ai/AI_DIFFICULTY_SPEC.md`` for calibration and difficulty
    ladder details.
    """

    def __init__(
        self,
        board_type: BoardType = BoardType.SQUARE8,
        max_moves: int | None = None,  # None = use theoretical max for board type
        reward_on: str = "terminal",  # "terminal" or "shaped"
        num_players: int = 2,
        *,
        default_seed: int | None = None,
        use_default_rules_engine: bool = True,
        rings_per_player: int | None = None,
        lps_rounds_required: int = 3,
        allow_early_cutoff: bool = False,
        rules: str = "classic",
    ):
        if isinstance(num_players, bool) or not isinstance(num_players, int) or not (2 <= num_players <= 4):
            raise ValueError(f"num_players must be in [2, 4], got {num_players!r}")
        if max_moves is not None and (
            isinstance(max_moves, bool) or not isinstance(max_moves, int) or max_moves <= 0
        ):
            raise ValueError(f"max_moves must be a positive int, got {max_moves!r}")
        if reward_on not in {"terminal", "shaped"}:
            raise ValueError(f"reward_on must be 'terminal' or 'shaped', got {reward_on!r}")
        if rings_per_player is not None and (
            isinstance(rings_per_player, bool)
            or not isinstance(rings_per_player, int)
            or rings_per_player <= 0
        ):
            raise ValueError(
                f"rings_per_player must be a positive int, got {rings_per_player!r}"
            )
        if (
            isinstance(lps_rounds_required, bool)
            or not isinstance(lps_rounds_required, int)
            or lps_rounds_required <= 0
        ):
            raise ValueError(
                f"lps_rounds_required must be a positive int, got {lps_rounds_required!r}"
            )

        self.board_type = board_type
        self.reward_on = reward_on
        self.num_players = num_players

        # Other rules can come with more rings, and so with longer games
        self._rules = rules
        self._rings_per_player = rings_per_player
        if rules != "classic" and rings_per_player is None:
            self._rings_per_player = rules_for_new_game(board_type, num_players, rules)["ringsPerPlayer"]

        # Determine max_moves. The cap is never below the proven maximum game
        # length, so it can never end a legal game early. A lower cap is
        # honoured only when the caller explicitly asks for an early cutoff
        # (partial rollouts, tests).
        theoretical_max = get_theoretical_max_moves(
            board_type, num_players, self._rings_per_player
        )
        if max_moves is None:
            self.max_moves = theoretical_max
        elif max_moves < theoretical_max and not allow_early_cutoff:
            logger.info(
                "max_moves=%d raised to the proven maximum game length %d "
                "for %s/%dp (pass allow_early_cutoff=True to cut games short).",
                max_moves,
                theoretical_max,
                board_type.value,
                num_players,
            )
            self.max_moves = theoretical_max
        else:
            self.max_moves = max_moves
        self._default_seed = default_seed
        self._state: GameState | None = None
        self._move_count: int = 0

        # Position repetition tracking for draw detection
        self._position_counts: dict[int, int] = {}
        self._repetition_threshold = REPETITION_THRESHOLD

        # Experimental overrides for ablation studies
        self._lps_rounds_required = lps_rounds_required

        self._use_default_rules_engine = use_default_rules_engine
        self._rules_engine: DefaultRulesEngine | None = None
        if use_default_rules_engine:
            # Shadow-contract / mutator-first behaviour is controlled by
            # environment flags (see DefaultRulesEngine); we do not override
            # those here.
            self._rules_engine = DefaultRulesEngine()
        # Force host-side bookkeeping synthesis when requested (used by
        # canonical generators to mirror TS orchestration).
        self._force_bookkeeping_moves = os.getenv(
            "RINGRIFT_FORCE_BOOKKEEPING_MOVES", ""
        ).lower() in {"1", "true", "yes", "on"}

        # FSM validation for phase-to-move contract enforcement.
        # Mode is controlled by RINGRIFT_FSM_VALIDATION_MODE environment variable:
        # - "off" (default): No validation
        # - "shadow": Logs violations but continues processing
        # - "active": Raises FSMValidationError on violations (fail-fast)
        self._fsm: TurnFSM | None = None
        fsm_mode = get_fsm_mode()
        if fsm_mode != "off":
            self._fsm = TurnFSM(mode=fsm_mode)
            logger.info(f"FSM validation enabled in '{fsm_mode}' mode")

    def reset(self, seed: int | None = None) -> GameState:
        """Reset the environment and return the initial observation.

        Parameters
        ----------
        seed:
            Optional RNG seed. When ``None`` and a ``default_seed`` was
            supplied at construction time, that default is used. The
            seed is threaded through :func:`seed_all`, which initialises
            Python ``random``, NumPy, and torch RNGs in a consistent way
            for training/evaluation runs.

        Returns
        -------
        GameState
            Fresh initial state for the configured board and player
            count.
        """
        if seed is None:
            seed = self._default_seed
        if seed is not None:
            # Use the central training seeding utility so that Python
            # random, NumPy, and torch (including CUDA/cuDNN flags) are
            # all initialised consistently for this environment.
            if seed_all is None:
                raise ImportError(
                    "Seeded reset requires app.training.seed_utils, which "
                    "needs torch. Install torch or call reset() without a seed."
                )
            seed_all(seed)

        # Reuse a shared helper from initial_state.
        # Avoid circular import by importing inside method.
        from app.training.initial_state import create_initial_state

        self._state = create_initial_state(
            board_type=self.board_type,
            num_players=self.num_players,
            rings_per_player_override=self._rings_per_player,
            lps_rounds_required=self._lps_rounds_required,
            rules=self._rules,
        )
        self._move_count = 0

        # Reset position repetition tracking
        self._position_counts = {}
        # Record initial position
        if hasattr(self._state, 'zobrist_hash') and self._state.zobrist_hash:
            self._position_counts[self._state.zobrist_hash] = 1

        # Reset FSM state for the new episode.
        if self._fsm is not None:
            self._fsm.reset()

        return self._state

    @property
    def state(self) -> GameState:
        """Return the current GameState.

        This property is mainly provided for convenience in tests and
        diagnostic tooling; training loops should treat the object
        returned from :meth:`reset` / :meth:`step` as the canonical
        observation.
        """
        assert self._state is not None, "Call reset() before using env"
        return self._state

    def legal_moves(self) -> list[Move]:
        """Return legal moves for the current player.

        Per RR-CANON-R076, the core rules layer (GameEngine.get_valid_moves)
        returns ONLY interactive moves. When there are no interactive moves,
        this host-level method checks for phase requirements and synthesizes
        the appropriate bookkeeping move (no_*_action, forced_elimination).

        The returned list contains fully-specified :class:`Move`
        instances and matches the behaviour of the TypeScript shared
        engine for the same state.

        Delegated to MoveGenerationMixin for testability.
        """
        return self._get_legal_moves()

    def step(
        self, move: Move
    ) -> tuple[GameState, float, bool, dict[str, Any]]:
        """Apply a move and advance the environment.

        Parameters
        ----------
        move:
            A legal :class:`Move` for the current player. Legality is
            not re-validated here; callers are expected to pass moves
            drawn from :meth:`legal_moves` or validated by the rules
            engine.

        Returns
        -------
        observation:
            The updated :class:`GameState`.
        reward:
            Scalar reward from the perspective of ``move.player``
            according to the configured ``reward_on`` mode.
        done:
            ``True`` if the episode has terminated either because the
            rules engine finished the game or because ``max_moves`` was
            reached.
        info:
            A dictionary with episode metadata; see class docstring for
            the stable fields.
        """
        # Reject stepping on an already-terminated episode before touching
        # FSM state or incrementing _move_count.
        if self.state.game_status != GameStatus.ACTIVE:
            raise RuntimeError(
                f"Cannot call step() on a terminated episode "
                f"(status={self.state.game_status.value}); call reset() first"
            )

        # Enforce canonical phase→MoveType mapping at the host boundary
        # before delegating to the underlying rules engine. This mirrors
        # the guard in GameEngine.apply_move and ensures that any client
        # attempting to apply an illegal move/phase combination fails
        # early during training and self-play.
        GameEngine._assert_phase_move_invariant(self.state, move)

        # Enforce turn ownership at the host boundary BEFORE invoking FSM
        # validation so a rejected wrong-player move never mutates FSM state.
        if move.player != self.state.current_player:
            raise ValueError(
                f"Move player {move.player} does not match current player {self.state.current_player}"
            )

        # FSM validation: validate user-provided move against phase-to-move contract.
        # In shadow mode, violations are logged but processing continues.
        # In active mode, FSMValidationError is raised for fail-fast debugging.
        if self._fsm is not None:
            self._fsm.validate_and_send(
                self.state.current_phase, move, self.state
            )

        # Note: Move history length could be tracked here to detect any
        # additional bookkeeping moves (e.g., no_territory_action) appended
        # by the rules engine, but is currently unused.


        # Apply move via the canonical Python rules engine.
        # Use trace_mode=True to prevent automatic phase skipping (e.g., jumping
        # from MOVEMENT directly to TERRITORY_PROCESSING when there are no lines).
        # This ensures all bookkeeping moves (no_line_action, no_territory_action,
        # forced_elimination) are explicitly emitted and recorded for replay parity.
        if self._rules_engine is not None:
            self._state = self._rules_engine.apply_move(
                self.state,
                move,
                trace_mode=True,
            )
        else:
            self._state = GameEngine.apply_move(self.state, move, trace_mode=True)

        self._move_count += 1

        # Auto-satisfy any pending phase requirements per RR-CANON-R075/R076.
        # Delegated to BookkeepingMoveHandlerMixin for testability.
        auto_generated_moves = self._apply_auto_bookkeeping_moves()

        # Evaluate termination conditions using mixin method
        (
            terminated_by_rules,
            terminated_by_budget,
            terminated_by_repetition,
            done,
        ) = self._evaluate_termination_state()

        # Build base info dict
        info: dict[str, Any] = {
            "winner": self._state.winner,
            "move_count": self._move_count,
            "auto_generated_moves": auto_generated_moves,
            "terminated_by_repetition": terminated_by_repetition,
        }

        # Log anomalies for games hitting max_moves without winner
        theoretical_max = get_theoretical_max_moves(
            self.board_type, self.num_players, self._rings_per_player
        )
        anomaly_info = self._log_non_termination_anomaly(
            terminated_by_budget, terminated_by_rules, theoretical_max
        )
        info.update(anomaly_info)

        # Calculate reward using mixin method
        reward = self._calculate_episode_reward(self._state, move, done=done)

        # Populate terminal info using mixin method
        if done:
            terminal_info = self._populate_terminal_info(
                terminated_by_rules, terminated_by_budget, terminated_by_repetition
            )
            info.update(terminal_info)
        else:
            # For non-terminal steps expose the next state's legal moves so
            # callers do not need to re-query the engine.
            info["legal_moves"] = self.legal_moves()

        return self._state, reward, done, info
