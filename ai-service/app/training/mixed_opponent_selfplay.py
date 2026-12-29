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
- Earlier networks - Files named in config.earlier_networks, chosen by PFSP

The network whose policy is recorded sits in another seat each game.

Default mix (another one for square8 and for 3 players):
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
from pathlib import Path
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
        "earlier_network": (2, 4),  # One of config.earlier_networks, chosen by PFSP
    }

    # Share of the games against earlier networks, if the mix doesn't give them one
    EARLIER_NETWORK_SHARE = 0.25

    def __init__(self, config: SelfplayConfig, opponent_mix: dict[str, float] | None = None):
        """Initialize mixed opponent selfplay.

        Args:
            config: Selfplay configuration
            opponent_mix: Dict mapping opponent type to probability.
                         If None, uses config.opponent_mix, or else player-count-appropriate defaults.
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
            opponent_mix = config.opponent_mix
        if opponent_mix is None:
            opponent_mix = self.get_opponent_mix_for_board(
                config.board_type, config.num_players
            )
        if config.earlier_networks and "earlier_network" not in opponent_mix:
            share = self.EARLIER_NETWORK_SHARE
            total = sum(opponent_mix.values())
            opponent_mix = {k: v * (1 - share) for k, v in opponent_mix.items()}
            opponent_mix["earlier_network"] = share * total
        elif opponent_mix.get("earlier_network") and not config.earlier_networks:
            raise ValueError("The opponent mix has 'earlier_network', but no earlier networks are named")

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
        self._network_mcts = None  # The player whose policy is recorded, in another seat each game
        self._earlier_players: dict[str, Any] = {}  # Earlier networks by name
        self._earlier_player = None  # The one that plays in this game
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
        """Load the network player and every opponent of the mix, or raise."""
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

        # One player of every game is the network with Gumbel MCTS. This captures move_probs
        # (policy targets) in ALL games, not just in those with MCTS opponents.
        # This matches AlphaZero training where MCTS is always used for policy generation.
        budget = self.config.simulation_budget or GUMBEL_BUDGET_QUALITY
        self._network_mcts = create_mcts(
            board_type=board_type.value,
            num_players=self.config.num_players,
            player_number=1,  # run_game() sets the seat
            mode="standard",
            simulation_budget=budget,
            device=device,
            nn_model_id=named_network,
        )
        self._require_network("the network player (mcts)", self._network_mcts, board_type)
        logger.info(f"  Initialized the network player's MCTS (budget={budget}) for move_probs generation")

        # Earlier networks play with the same search. From here on PFSP may choose them.
        for named in self.config.earlier_networks or ():
            path = self._find_network(named)
            name = Path(path).stem
            if name in self._earlier_players:
                raise RuntimeError(f"Two earlier networks are called {name}, so no games are played")
            player = create_mcts(
                board_type=board_type.value,
                num_players=self.config.num_players,
                mode="standard",
                simulation_budget=budget,
                device=device,
                nn_model_id=path,
            )
            self._require_network(f"the earlier network {name}", player, board_type)
            self._earlier_players[name] = player
            self._loaded_opponents.add(name)
            config_key = f"{self.config.board_type}_{self.config.num_players}p"
            if self._pfsp_selector and name not in self._pfsp_selector.get_available_opponents(config_key):
                self._pfsp_selector.register_model(name, config_key)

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
            # evaluate() is told the seat at every move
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

    @staticmethod
    def _find_network(named: str) -> str:
        """The path of a network named in the config: a file, or a name in models/."""
        model_dir = Path(__file__).parent.parent.parent / "models"
        file = Path(named if named.endswith(".pth") else f"{named}.pth").expanduser()
        for path in (Path.cwd() / file, model_dir.parent / file, model_dir / file):
            if path.is_file():
                return str(path)
        raise RuntimeError(f"The network {named} can't be found, so no games are played")

    def _choose_earlier_network(self) -> str:
        """The earlier network for the next game: by PFSP, or by lot if that is switched off."""
        return self._get_pfsp_context()[1] or self._rng.choice(list(self._earlier_players))

    def _get_model_path(self) -> str | None:
        """Get the model path for neural network-based opponents.

        Returns:
            Path to model checkpoint, or None if not available.

        Raises:
            RuntimeError: The config names a network (nn_model_id) that isn't there.
        """
        if self.config.nn_model_id:
            return self._find_network(self.config.nn_model_id)
        model_dir = Path(__file__).parent.parent.parent / "models"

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

        start_time = time.time()
        game_id = str(uuid.uuid4())

        # Select opponent type for this game
        opponent_type = self.select_opponent_for_game()

        # The other opponents aren't networks that PFSP could choose
        earlier_network = None
        if opponent_type == "earlier_network":
            earlier_network = self._choose_earlier_network()
            self._earlier_player = self._earlier_players[earlier_network]

        # The network starts in another seat each game, so that it learns from all of them
        network_seat = game_idx % self.config.num_players + 1
        if self._network_mcts is not None:
            self._network_mcts.player_number = network_seat

        initial_state, max_moves = self._new_game(BoardType(self.config.board_type))
        state = initial_state
        moves = []
        move_objects = []
        move_probs_list = []  # Jan 2026: Capture MCTS policy distributions for training
        move_origins = []  # How each move was chosen
        opponent_fallbacks = 0

        while state.game_status != GameStatus.COMPLETED and len(moves) < max_moves:
            current_player = state.current_player
            is_opponent = current_player != network_seat

            # The network always uses MCTS, whose move_probs are the policy targets for training.
            # The other players use the mixed strategy for diverse training signal.
            move_probs = None
            with observe_search() as evidence:
                if not is_opponent:
                    move, move_probs = self._get_network_move(state)
                else:
                    move = self._get_move_for_opponent(opponent_type, state, current_player)

            if not move:
                break

            if evidence.failure:
                # Another player stood in, or the search or its network failed
                origin = "fallback"
                move_probs = None  # Not what the network's search would teach
                opponent_fallbacks += is_opponent
            elif evidence.no_search == "only move":
                origin = "forced"
            elif evidence.no_search == "random move" or (is_opponent and opponent_type == "random"):
                origin = "random"
            elif is_opponent and opponent_type == "policy_only":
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

        # Record PFSP result. With fallbacks, the result isn't one between these two.
        if earlier_network is not None and not fallbacks:
            current_model, _ = self._get_pfsp_context()
            is_draw = winner is None or winner <= 0
            self.record_pfsp_result(current_model, earlier_network, winner == network_seat, is_draw)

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
                "network_seat": network_seat,
                "opponent_model_id": earlier_network,
            },
            initial_state=initial_state,
            final_state=state,
            move_objects=move_objects,
            move_probs=move_probs_list,  # Jan 2026: Include MCTS policy distributions
        )

    def _get_network_move(self, state: GameState) -> tuple[Move | None, dict[str, float] | None]:
        """Get the network player's MCTS move and its visit distribution, the policy training target.

        If the search fails, another player stands in and the move is recorded as a fallback.
        """
        try:
            if self._network_mcts is None:
                raise RuntimeError("it isn't loaded")
            move = self._network_mcts.select_move(state)
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, OSError) as e:
            logger.debug(f"The network player's MCTS failed: {e}")
            return self._get_stand_in_move("mcts", state, state.current_player), None
        if not move:
            return None, None

        try:
            moves_list, probs_list = self._network_mcts.get_visit_distribution()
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
        elif opponent_type == "earlier_network":
            if self._earlier_player is not None:
                self._earlier_player.player_number = current_player
                return self._earlier_player.select_move(state)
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
