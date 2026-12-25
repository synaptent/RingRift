"""Mixed Opponent Selfplay - Diverse opponent training with full harness variety.

This module enables selfplay with a configurable mix of opponent types.
All search algorithms support 2-4 players as of December 2025:

- Random opponents - Pure exploration, maximum diversity
- Heuristic opponents - Fast tactical play
- MCTS opponents - Strong strategic play via Gumbel MCTS
- Minimax opponents - Alpha-beta (2p) or Paranoid search (3-4p)
- MaxN opponents - Multi-player score vector search
- BRS opponents - Best Reply Search (fast approximation)
- PolicyOnly opponents - Direct neural network policy sampling
- Descent opponents - Gradient-based move selection

Default mix (unified for all player counts):
  random(10%), heuristic(15%), mcts(20%), minimax(15%),
  maxn(10%), brs(10%), policy_only(10%), descent(10%)

This creates a robust training curriculum where the model learns to handle
opponents of varying skill levels and search styles, improving generalization.

Usage:
    from app.training.mixed_opponent_selfplay import MixedOpponentSelfplayRunner

    runner = MixedOpponentSelfplayRunner.from_config(
        board_type="hex8",
        num_players=2,
        num_games=1000,
        opponent_mix={"random": 0.15, "heuristic": 0.25, "mcts": 0.25, "minimax": 0.20, "policy_only": 0.15}
    )
    stats = runner.run()

Or via scripts/selfplay.py:
    python scripts/selfplay.py --board hex8 --num-players 2 --mixed-opponents --num-games 1000
"""

from __future__ import annotations

import logging
import math
import random
import time
import uuid
from typing import TYPE_CHECKING, Any

from ..ai.inference_evidence import observe_search, record_fallback
from .selfplay_config import EngineMode, SelfplayConfig
from .selfplay_runner import GameResult, SelfplayRunner

if TYPE_CHECKING:
    from ..models import GameState, Move

logger = logging.getLogger(__name__)


class MixedOpponentSelfplayRunner(SelfplayRunner):
    """Selfplay runner with mixed opponent diversity.

    Generates games against a mix of 8 opponent types, all supporting 2-4 players:
    - Random: Pure random moves for maximum exploration
    - Heuristic: Fast heuristic AI for tactical diversity
    - MCTS: Monte Carlo Tree Search for strategic depth (Gumbel MCTS)
    - Minimax: Alpha-beta (2p) or Paranoid search (3-4p)
    - MaxN: Multi-player score vector search
    - BRS: Best Reply Search - fast approximation to Max-N
    - PolicyOnly: Direct neural network policy sampling
    - Descent: Gradient-based move selection

    All search algorithms support 2-4 players. The unified default mix provides
    maximum training diversity across different search strategies.
    """

    # Default mix for all player counts (unified Dec 31, 2025, updated Jan 14, 2026)
    # Jan 14, 2026: Reduced heuristic from 50% to 25% - skill ceiling fix.
    # 50% heuristic created a ceiling where models couldn't surpass heuristic AI.
    # Target: ~25% heuristic, ~45% NN-based, ~30% search diversity
    DEFAULT_MIX = {
        "random": 0.05,       # Pure exploration (baseline)
        "heuristic": 0.25,    # Reduced from 0.50 - prevents skill ceiling
        "mcts": 0.30,         # Increased from 0.15 - more NN training signal
        "minimax": 0.05,      # Alpha-beta/Paranoid search
        "maxn": 0.05,         # Max-N score vectors
        "brs": 0.05,          # Fast best-reply search
        "policy_only": 0.15,  # Increased from 0.10 - direct NN policy
        "descent": 0.10,      # Increased from 0.05 - gradient-based
    }

    # Legacy aliases for backward compatibility
    DEFAULT_MIX_2P = DEFAULT_MIX
    DEFAULT_MIX_MULTIPLAYER = DEFAULT_MIX

    # Board-specific opponent mixes (Jan 14, 2026)
    # Square8's heuristic AI is stronger than hex8's due to simpler board patterns.
    # With 50% heuristic opponents, the NN trains against a ceiling it can never surpass.
    # Solution: Reduce heuristic weight for square8, boost NN-based opponents.
    BOARD_SPECIFIC_MIX: dict[str, dict[str, float]] = {
        "square8": {
            "random": 0.05,
            "heuristic": 0.30,    # Reduced from 0.50 - heuristic too strong for square8
            "mcts": 0.25,         # Increased from 0.15 - more NN training signal
            "minimax": 0.05,
            "maxn": 0.05,
            "brs": 0.05,
            "policy_only": 0.15,  # Increased from 0.10
            "descent": 0.10,      # Increased from 0.05
        },
        # Other boards (hex8, square19, hexagonal) use DEFAULT_MIX
        # Their heuristic AI is not as dominant relative to NN training
    }

    # 3-player specific opponent mix (Jan 27, 2026)
    # 3-player games develop rock-paper-scissors dynamics that require more diversity.
    # hexagonal_3p was stuck at 1400 Elo with default mix - need to break RPS patterns.
    # Key changes: More random exploration, boost maxn (designed for multiplayer),
    # reduce heuristic ceiling, increase search diversity.
    OPPONENT_MIX_3P: dict[str, float] = {
        "random": 0.10,       # Doubled from 0.05 - more exploration to break RPS
        "heuristic": 0.20,    # Reduced from 0.25 - less ceiling, more room to grow
        "mcts": 0.30,         # Keep high - quality NN training signal
        "minimax": 0.05,      # Paranoid search for 3p
        "maxn": 0.10,         # Doubled from 0.05 - maxn is designed for multiplayer
        "brs": 0.05,          # Fast best-reply approximation
        "policy_only": 0.10,  # Direct NN policy
        "descent": 0.10,      # Gradient-based
    }

    @classmethod
    def get_opponent_mix_for_board(
        cls, board_type: str, num_players: int = 2
    ) -> dict[str, float]:
        """Get opponent mix for board type and player count.

        Args:
            board_type: Board type string (e.g., 'square8', 'hex8')
            num_players: Number of players (2, 3, or 4)

        Returns:
            Opponent mix dict with probabilities for each opponent type.
            Priority: 3-player specific mix > board-specific mix > DEFAULT_MIX.
        """
        # Jan 27, 2026: 3-player games need special diversity to break RPS dynamics
        if num_players == 3:
            return cls.OPPONENT_MIX_3P.copy()
        board_key = getattr(board_type, "value", str(board_type)).strip().lower()
        return cls.BOARD_SPECIFIC_MIX.get(board_key, cls.DEFAULT_MIX).copy()

    # Opponent types and their player count restrictions
    # Dec 31, 2025: All search algorithms now support 2-4 players
    # - Minimax uses Paranoid algorithm for 3-4p (opponents form coalition)
    # - MaxN uses score vectors (works for any player count)
    # - BRS uses best-reply approximation (works for any player count)
    OPPONENT_PLAYER_RESTRICTIONS = {
        "random": (2, 4),      # All player counts
        "heuristic": (2, 4),   # All player counts
        "mcts": (2, 4),        # All player counts
        "minimax": (2, 4),     # 2-4 players (Paranoid for 3-4p)
        "maxn": (2, 4),        # 2-4 players (score vectors)
        "brs": (2, 4),         # 2-4 players (best-reply)
        "policy_only": (2, 4), # All player counts
        "descent": (2, 4),     # All player counts
    }

    def __init__(self, config: SelfplayConfig, opponent_mix: dict[str, float] | None = None):
        """Initialize mixed opponent selfplay.

        Args:
            config: Selfplay configuration
            opponent_mix: Dict mapping opponent type to probability.
                         If None, uses player-count-appropriate defaults.
        """
        # Set engine mode to MIXED for metadata tracking
        config.engine_mode = EngineMode.MIXED
        super().__init__(config)

        # Instance-local RNG for deterministic opponent sampling when seeded
        seed = getattr(config, "seed", None)
        self._rng = random.Random(seed) if seed is not None else random.Random()

        # Select default mix based on board type and player count (Jan 14, 2026)
        # Square8 uses reduced heuristic (30% vs 50%) due to stronger heuristic AI
        # Jan 27, 2026: 3-player games use OPPONENT_MIX_3P to break RPS dynamics
        if opponent_mix is None:
            opponent_mix = self.get_opponent_mix_for_board(
                config.board_type, config.num_players
            )

        # Validate & filter out opponents incompatible with this player count
        self.opponent_mix = self._filter_compatible_opponents(opponent_mix, config.num_players)
        if not self.opponent_mix:
            raise ValueError(
                f"Opponent mix must contain at least one compatible opponent with "
                f"positive probability for {config.num_players} players"
            )

        # Validate mix sums to ~1.0 and normalize
        total = sum(self.opponent_mix.values())
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError(
                f"Opponent mix probabilities must sum to a positive finite value, got {total!r}"
            )
        if abs(total - 1.0) > 0.01:
            logger.warning(
                f"Opponent mix probabilities sum to {total:.3f}, not 1.0. "
                "Normalizing to ensure valid distribution."
            )
        if abs(total - 1.0) > 1e-12:
            self.opponent_mix = {k: v / total for k, v in self.opponent_mix.items()}

        # Track opponent usage for reporting
        self._opponent_counts = dict.fromkeys(self.opponent_mix, 0)

        # AI engines - initialized in setup()
        self._player1_mcts = None  # Jan 14, 2026: Always use MCTS for player 1 move_probs
        self._random_ai = None
        self._heuristic_ais = {}
        self._mcts_ai = None
        self._minimax_ai = None
        self._maxn_ai = None
        self._brs_ai = None
        self._policy_only_ai = None
        self._descent_ai = None
        self._engine = None

    def _filter_compatible_opponents(
        self, mix: dict[str, float], num_players: int
    ) -> dict[str, float]:
        """Filter opponent mix to only include types compatible with player count.

        Args:
            mix: Original opponent mix
            num_players: Number of players in game

        Returns:
            Filtered mix with only compatible opponent types
        """
        filtered: dict[str, float] = {}
        for opponent_type, prob in mix.items():
            if opponent_type not in self.OPPONENT_PLAYER_RESTRICTIONS:
                raise ValueError(
                    f"Unknown opponent type: {opponent_type!r}. "
                    f"Valid types: {sorted(self.OPPONENT_PLAYER_RESTRICTIONS)}"
                )
            if (
                isinstance(prob, bool)
                or not isinstance(prob, (int, float))
                or not math.isfinite(prob)
            ):
                raise ValueError(
                    f"Opponent probability for {opponent_type!r} must be finite, got {prob!r}"
                )
            if prob < 0.0:
                raise ValueError(
                    f"Opponent probability for {opponent_type!r} must be >= 0, got {prob!r}"
                )
            if prob == 0.0:
                continue
            min_players, max_players = self.OPPONENT_PLAYER_RESTRICTIONS[opponent_type]
            if min_players <= num_players <= max_players:
                filtered[opponent_type] = float(prob)
            else:
                logger.debug(
                    f"Excluding {opponent_type} (requires {min_players}-{max_players}p) "
                    f"for {num_players}-player game"
                )
        return filtered

    def setup(self) -> None:
        """Initialize AI engines for each opponent type.

        Raises:
            RuntimeError: A player of the mix can't be loaded. No game is played then:
                another player would take its place under its name.
        """
        super().setup()
        try:
            self._load_players()
        except Exception:
            self.teardown()  # run() only does this once the games have begun
            raise

    def _load_players(self) -> None:
        """Load player 1 and every opponent of the mix, or raise."""
        from ..ai.factory import AIFactory, create_mcts
        from ..ai.gumbel_common import GUMBEL_BUDGET_QUALITY, GUMBEL_BUDGET_STANDARD
        from ..ai.harness import HarnessType
        from ..game_engine import GameEngine
        from ..models import AIConfig, AIType, BoardType

        self._engine = GameEngine
        board_type = BoardType(self.config.board_type)

        logger.info(f"  Opponent mix: {self.opponent_mix}")

        # Get model path for neural network-based opponents
        model_path = self._get_model_path()
        # MCTS finds the default network itself, but has to be told of another one
        named_network = model_path if self.config.nn_model_id else None

        # Respect explicit device, otherwise honor use_gpu flag (auto vs cpu)
        device = self.config.device or (
            "auto" if getattr(self.config, "use_gpu", True) else "cpu"
        )

        # Jan 14, 2026: CRITICAL FIX - Always initialize MCTS for player 1
        # This ensures we capture move_probs (policy targets) for ALL games, not just
        # the 15% that use MCTS opponents. Player 1 uses Gumbel MCTS to generate
        # high-quality policy targets, while opponents use the mixed strategy.
        # This matches AlphaZero training where MCTS is always used for policy generation.
        budget = self.config.simulation_budget or GUMBEL_BUDGET_QUALITY
        self._player1_mcts = create_mcts(
            board_type=board_type.value,
            num_players=self.config.num_players,
            player_number=1,  # Critical: player 1's perspective
            mode="standard",
            simulation_budget=budget,
            device=device,
            nn_model_id=named_network,
        )
        self._require_network("player 1 (mcts)", self._player1_mcts, board_type)
        logger.info(f"  Initialized Player 1 MCTS (budget={budget}) for move_probs generation")

        # Initialize random AI (if needed)
        if self.opponent_mix.get("random", 0) > 0:
            ai_config = AIConfig(
                board_type=board_type,
                num_players=self.config.num_players,
                difficulty=1,  # Minimum difficulty for random
            )
            # Random AI player_number is synchronized per turn in _get_move_for_opponent
            self._random_ai = AIFactory.create(
                AIType.RANDOM,
                player_number=1,
                config=ai_config,
            )

        # Initialize heuristic AIs (if needed)
        if self.opponent_mix.get("heuristic", 0) > 0:
            ai_config = AIConfig(
                board_type=board_type,
                num_players=self.config.num_players,
                difficulty=6,  # Mid-level heuristic
            )
            for p in range(1, self.config.num_players + 1):
                self._heuristic_ais[p] = AIFactory.create(
                    AIType.HEURISTIC,
                    player_number=p,
                    config=ai_config,
                )

        # Initialize MCTS AI (if needed)
        if self.opponent_mix.get("mcts", 0) > 0:
            self._mcts_ai = create_mcts(
                board_type=board_type.value,
                num_players=self.config.num_players,
                mode="standard",
                simulation_budget=budget,
                device=device,
                nn_model_id=named_network,
            )
            self._require_network("mcts", self._mcts_ai, board_type)

        # Minimax, MaxN and BRS get no network, so they search with the hand-written evaluation.
        # create_harness() refuses the network of the other players for them.

        # Initialize Minimax AI (2-4 players via Paranoid algorithm)
        if self.opponent_mix.get("minimax", 0) > 0:
            self._minimax_ai = self._load_harness(
                HarnessType.MINIMAX,
                board_type,
                # Use shallower depth for 3-4p (Paranoid has higher branching)
                depth=4 if self.config.num_players == 2 else 3,
                difficulty=6,
            )

        # Initialize MaxN AI (2-4 players with score vectors)
        if self.opponent_mix.get("maxn", 0) > 0:
            self._maxn_ai = self._load_harness(
                HarnessType.MAXN,
                board_type,
                # Shallower depth for multiplayer (exponential branching)
                depth=3 if self.config.num_players >= 3 else 4,
                difficulty=5,
            )

        # Initialize BRS AI (2-4 players with best-reply approximation)
        if self.opponent_mix.get("brs", 0) > 0:
            self._brs_ai = self._load_harness(
                HarnessType.BRS,
                board_type,
                depth=4,  # BRS is faster, can go deeper
                difficulty=5,
            )

        # Initialize PolicyOnly AI (if needed)
        if self.opponent_mix.get("policy_only", 0) > 0:
            self._policy_only_ai = self._load_harness(
                HarnessType.POLICY_ONLY,
                board_type,
                needs_network=True,
                model_path=model_path,
                difficulty=5,
            )

        # Initialize Descent AI (if needed)
        if self.opponent_mix.get("descent", 0) > 0:
            self._descent_ai = self._load_harness(
                HarnessType.DESCENT,
                board_type,
                needs_network=True,
                model_path=model_path,
                simulations=GUMBEL_BUDGET_STANDARD,  # 150 for balanced exploration
                difficulty=5,
            )

    def _load_harness(
        self, harness_type: Any, board_type: Any, *, needs_network: bool = False, **options: Any
    ) -> Any:
        """Create an opponent together with its AI, which would otherwise be made at its first move.

        Raises:
            RuntimeError: The opponent or its network can't be loaded.
        """
        from ..ai.harness import create_harness

        name = harness_type.value
        try:
            harness = create_harness(
                harness_type, board_type=board_type, num_players=self.config.num_players, **options
            )
            # Player 1 is always the MCTS player, so the first opponent is player 2
            harness._underlying_ai = harness._create_underlying_ai(2)
        except Exception as e:
            raise RuntimeError(f"Opponent {name} can't be loaded, so no games are played: {e}") from e
        if needs_network:
            self._require_network(name, harness._underlying_ai, board_type)
        logger.info(f"  Initialized {name} opponent")
        return harness

    def _require_network(self, name: str, ai: Any, board_type: Any) -> None:
        """Raise unless this AI plays with a trained network made for this number of players."""
        network = getattr(ai, "neural_net", None)
        reason = "it has no network"
        if getattr(ai, "nnue_policy", None) is not None:
            if not self.config.nn_model_id:
                return  # policy_only can use this one instead
            reason = f"it would play with its NNUE instead of {self.config.nn_model_id}"
        elif network is not None:
            try:
                # Descent would only load the file at its first move, and go on without it
                network._ensure_model_initialized(board_type, self.config.num_players)
            except Exception as e:
                raise RuntimeError(f"The network of {name} can't be loaded, so no games are played: {e}") from e
            reason = "its network has no trained weights"
            if network.loaded_checkpoint_path is not None:
                outputs = getattr(getattr(network, "model", None), "num_players", None)
                if outputs == self.config.num_players:
                    return
                reason = (
                    f"the network {network.loaded_checkpoint_path} has {outputs} value outputs, "
                    f"but the game has {self.config.num_players} players"
                )
        raise RuntimeError(f"{name} can't play as itself, so no games are played: {reason}")

    def _get_model_path(self) -> str | None:
        """Get the model path for neural network-based opponents.

        Returns:
            Path to model checkpoint, or None if not available.

        Raises:
            RuntimeError: The config names a network (nn_model_id) that isn't there.
        """
        from pathlib import Path

        model_dir = Path(__file__).parent.parent.parent / "models"

        # A network named in the config: a file, or a name in models/
        if named := self.config.nn_model_id:
            file = Path(named if named.endswith(".pth") else f"{named}.pth").expanduser()
            for path in (Path.cwd() / file, model_dir.parent / file, model_dir / file):
                if path.is_file():
                    return str(path)
            raise RuntimeError(f"The network {named} can't be found, so no games are played")

        # Try to find canonical model for this config
        config_key = f"{self.config.board_type}_{self.config.num_players}p"

        # Check for canonical model
        canonical_path = model_dir / f"canonical_{config_key}.pth"
        if canonical_path.exists():
            return str(canonical_path)

        # Check for ringrift_best symlink
        best_path = model_dir / f"ringrift_best_{config_key}.pth"
        if best_path.exists():
            return str(best_path)

        logger.debug(f"No model found for {config_key}, neural opponents may fail")
        return None

    def select_opponent_for_game(self) -> str:
        """Select opponent type for next game based on configured mix.

        Returns:
            Opponent type: "random", "heuristic", or "mcts"
        """
        # Sample from weighted distribution using instance-local RNG
        opponent_types = list(self.opponent_mix.keys())
        weights = [self.opponent_mix[t] for t in opponent_types]

        selected = self._rng.choices(opponent_types, weights=weights, k=1)[0]
        self._opponent_counts[selected] += 1

        return selected

    def run_game(self, game_idx: int) -> GameResult:
        """Run a single game with a randomly selected opponent type.

        Args:
            game_idx: Game index

        Returns:
            GameResult with game metadata including opponent type
        """
        from ..models import BoardType, GameStatus
        from ..rules.core import host_move_cap
        from ..training.initial_state import create_initial_state

        start_time = time.time()
        game_id = str(uuid.uuid4())

        # Select opponent type for this game
        opponent_type = self.select_opponent_for_game()

        # PFSP opponent selection (Phase 7 - December 2025)
        current_model, pfsp_opponent = self._get_pfsp_context()

        board_type = BoardType(self.config.board_type)
        initial_state = create_initial_state(board_type, self.config.num_players)
        state = initial_state
        moves = []
        move_objects = []
        move_probs_list = []  # Jan 2026: Capture MCTS policy distributions for training
        move_origins = []  # How each move was chosen
        opponent_fallbacks = 0

        max_moves = host_move_cap(
            self.config.max_moves,
            board_type,
            self.config.num_players,
            allow_early_cutoff=self.config.allow_early_cutoff,
        )

        while state.game_status != GameStatus.COMPLETED and len(moves) < max_moves:
            current_player = state.current_player

            # Jan 14, 2026: CRITICAL FIX - Player 1 always uses MCTS for move_probs
            # This ensures we capture high-quality policy targets for training.
            # Opponents (players 2+) use the mixed strategy for diverse training signal.
            move_probs = None
            with observe_search() as evidence:
                if current_player == 1:
                    move, move_probs = self._get_player1_move(state)
                else:
                    move = self._get_move_for_opponent(opponent_type, state, current_player)

            if not move:
                break

            if evidence.failure:
                # Another player stood in, or the search or its network failed
                origin = "fallback"
                move_probs = None  # Not what the network's search would teach
                opponent_fallbacks += current_player != 1
            elif evidence.no_search == "only move":
                origin = "forced"
            elif evidence.no_search == "random move" or (current_player != 1 and opponent_type == "random"):
                origin = "random"
            elif current_player != 1 and opponent_type == "policy_only":
                origin = "drawn"  # By lot, with the network's probabilities
            else:
                origin = "search"
            move_origins.append(origin)
            move_probs_list.append(move_probs)

            state = self._engine.apply_move(state, move)
            moves.append({"player": current_player, "move": str(move)})
            move_objects.append(move)

        duration_ms = max(0.0, (time.time() - start_time) * 1000)
        winner = getattr(state, "winner", None)

        fallbacks = move_origins.count("fallback")
        if fallbacks:
            logger.warning(
                f"Game {game_id}: {fallbacks} of {len(moves)} moves are fallbacks, "
                f"{opponent_fallbacks} of them for the opponent {opponent_type}"
            )

        # Record PFSP result (RingRift players are 1-indexed; current model is Player 1).
        # With fallbacks, the result isn't one between these two.
        if pfsp_opponent is not None and not fallbacks:
            current_model_won = winner == 1
            is_draw = winner is None or winner <= 0
            self.record_pfsp_result(current_model, pfsp_opponent, current_model_won, is_draw)

        return GameResult(
            game_id=game_id,
            winner=winner,
            num_moves=len(moves),
            duration_ms=duration_ms,
            moves=moves,
            metadata={
                "engine": "mixed_opponent",
                "engine_mode": self.config.engine_mode.value,
                # Not the bare name if the opponent didn't choose all of its moves itself
                "opponent_type": f"{opponent_type}-with-fallback" if opponent_fallbacks else opponent_type,
                "move_origins": move_origins,
                "board_type": self.config.board_type,
                "num_players": self.config.num_players,
                "source": self.config.source,
                "pfsp_opponent": pfsp_opponent,
            },
            initial_state=initial_state,
            final_state=state,
            move_objects=move_objects,
            move_probs=move_probs_list,  # Jan 2026: Include MCTS policy distributions
        )

    def _get_player1_move(self, state: GameState) -> tuple[Move | None, dict[str, float] | None]:
        """Get player 1's MCTS move and its visit distribution, the policy training target.

        If the search fails, another player stands in and the move is recorded as a fallback.
        """
        try:
            if self._player1_mcts is None:
                raise RuntimeError("it isn't loaded")
            move = self._player1_mcts.select_move(state)
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, OSError) as e:
            logger.debug(f"Player 1 MCTS failed: {e}")
            return self._get_stand_in_move("mcts", state, 1), None
        if not move:
            return None, None

        try:
            moves_list, probs_list = self._player1_mcts.get_visit_distribution()
            if moves_list and probs_list:
                from app.training.mcts_labeling import build_move_key
                filtered_probs = {
                    build_move_key(m): float(p)
                    for m, p in zip(moves_list, probs_list, strict=False)
                    if isinstance(p, (int, float))
                    and not isinstance(p, bool)
                    and math.isfinite(p)
                }
                return move, filtered_probs or None
        except (AttributeError, TypeError, ValueError) as e:
            logger.debug(f"Could not extract move_probs: {e}")
        return move, None

    def _get_move_for_opponent(
        self, opponent_type: str, state: GameState, current_player: int
    ) -> Move | None:
        """Get move from the appropriate AI based on opponent type.

        If that AI fails, another player stands in and the move is recorded as a fallback.

        Args:
            opponent_type: Type of opponent ("random", "heuristic", "mcts", etc.)
            state: Current game state
            current_player: Current player number

        Returns:
            Selected move, or None if no move available
        """
        # Standard AI types using direct select_move
        if opponent_type == "random":
            if self._random_ai is not None:
                self._random_ai.player_number = current_player
                return self._random_ai.select_move(state)
        elif opponent_type == "heuristic":
            ai = self._heuristic_ais.get(current_player)
            if ai is not None:
                return ai.select_move(state)
        elif opponent_type == "mcts":
            if self._mcts_ai is not None:
                self._mcts_ai.player_number = current_player
                return self._mcts_ai.select_move(state)
        else:
            # Harness-based AI types using evaluate() interface
            harness_map = {
                "minimax": self._minimax_ai,
                "maxn": self._maxn_ai,
                "brs": self._brs_ai,
                "policy_only": self._policy_only_ai,
                "descent": self._descent_ai,
            }
            harness = harness_map.get(opponent_type)
            if harness is not None:
                try:
                    move, _ = harness.evaluate(state, current_player)
                    if opponent_type == "descent" and harness._underlying_ai.neural_net is None:
                        # After one failure it goes on without its network, also in later games
                        record_fallback("network_lost")
                    return move
                except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, OSError) as e:
                    logger.debug(f"{opponent_type} error: {e}")

        return self._get_stand_in_move(opponent_type, state, current_player)

    def _get_stand_in_move(self, name: str, state: GameState, current_player: int) -> Move | None:
        """Get a move from another player because the named one can't choose, and record that.

        Raises:
            RuntimeError: Nobody can stand in. The game then counts as failed and isn't stored.
        """
        record_fallback(f"{name}_unavailable")
        fallback_ai = self._heuristic_ais.get(current_player)
        if fallback_ai is not None:
            logger.debug(f"Falling back to heuristic for {name}")
            return fallback_ai.select_move(state)

        # Last resort: random AI
        if self._random_ai is not None:
            logger.debug(f"Falling back to random for {name}")
            self._random_ai.player_number = current_player
            return self._random_ai.select_move(state)

        raise RuntimeError(f"{name} can't choose a move, and no other player is loaded to stand in")

    def teardown(self) -> None:
        """Log opponent usage statistics before teardown."""
        super().teardown()

        # Report opponent distribution
        total_games = sum(self._opponent_counts.values())
        if total_games > 0:
            logger.info("Opponent usage distribution:")
            for opponent_type, count in sorted(self._opponent_counts.items()):
                pct = 100 * count / total_games
                target_pct = 100 * self.opponent_mix.get(opponent_type, 0)
                logger.info(
                    f"  {opponent_type}: {count}/{total_games} ({pct:.1f}%, "
                    f"target: {target_pct:.1f}%)"
                )
