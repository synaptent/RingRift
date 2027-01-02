"""
Shared core utilities for RingRift rules.
Mirrors src/shared/engine/core.ts
"""
from __future__ import annotations


from collections import Counter
from collections.abc import Sequence
from typing import NamedTuple, Protocol

from app.models import BoardState, BoardType, GameState, GameStatus, Player, Position


class BoardConfig(NamedTuple):
    """Board configuration matching TS BOARD_CONFIGS."""
    size: int
    total_spaces: int
    rings_per_player: int
    line_length: int


# Mirrors src/shared/types/game.ts BOARD_CONFIGS
BOARD_CONFIGS: dict[BoardType, BoardConfig] = {
    BoardType.SQUARE8: BoardConfig(
        size=8,
        total_spaces=64,
        rings_per_player=18,
        line_length=3,  # 8x8 uses 3-marker lines, larger boards use 4
    ),
    BoardType.SQUARE10: BoardConfig(
        size=10,
        total_spaces=100,
        rings_per_player=36,
        line_length=4,
    ),
    BoardType.SQUARE19: BoardConfig(
        size=19,
        total_spaces=361,
        rings_per_player=72,
        line_length=4,
    ),
    BoardType.HEXAGONAL: BoardConfig(
        size=25,                 # Bounding box = 2*radius + 1 = 25 for radius=12
        total_spaces=469,
        rings_per_player=96,
        line_length=4,
    ),
    BoardType.HEX8: BoardConfig(
        size=9,                  # Bounding box = 2*radius + 1 = 9 for radius=4
        total_spaces=61,         # 3r² + 3r + 1 = 61 for r=4
        rings_per_player=18,     # Same as square8
        line_length=4,           # Standard line length for hex boards
    ),
}


def get_line_length_for_board(board_type: BoardType) -> int:
    """
    Return the BASE line length for the given board type.
    Mirrors TS BOARD_CONFIGS[boardType].lineLength

    NOTE: For player-count-aware line length, use get_effective_line_length.
    """
    return BOARD_CONFIGS[board_type].line_length


def get_effective_line_length(board_type: BoardType, num_players: int) -> int:
    """
    Return the effective line length threshold for the given board and player count.

    Canonical semantics (RR-CANON-R120):
    - square8 2-player: line length = 4
    - square8 3-4 player: line length = 3
    - hex8 2-player: line length = 4
    - hex8 3-4 player: line length = 3
    - square10, square19 and hexagonal: line length = 4 (all player counts)
    """
    # Per RR-CANON-R120: square8 and hex8 2-player games require line length 4,
    # while 3-4 player games require line length 3.
    if board_type in (BoardType.SQUARE8, BoardType.HEX8):
        return 4 if num_players == 2 else 3

    # For all other configurations, use the base line_length from BOARD_CONFIGS:
    # - square10 and square19: 4
    # - hexagonal: 4
    return BOARD_CONFIGS[board_type].line_length


def get_victory_threshold(
    board_type: BoardType,
    num_players: int,
    rings_per_player_override: int | None = None,
) -> int:
    """
    Calculate the ring elimination victory threshold of a classic game (RR-CANON-R061).

    Standard games are won by points instead (RR-CANON-R063).

    Per RR-CANON-R061:
    victoryThreshold = round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))

    This is: (2/3 × ownStartingRings) + (1/3 × combinedOpponentRings)
    For 2-player games, this equals ringsPerPlayer (eliminated rings of any colour count).
    For 3-player: 24 (8×8), 96 (19×19), 128 (hex)
    For 4-player: 30 (8×8), 120 (19×19), 160 (hex)

    Args:
        board_type: The board type.
        num_players: Number of players.
        rings_per_player_override: Optional override for rings per player (for experiments).
    """
    rings_per_player = rings_per_player_override or BOARD_CONFIGS[board_type].rings_per_player
    return round(rings_per_player * (2/3 + (1/3) * (num_players - 1)))


# Records a single turn can contain that neither change the board nor belong
# to a board-changing action: skip_placement / no_placement_action,
# no_movement_action, skip_capture, no_line_action,
# no_territory_action / skip_territory_processing, skip_recovery.
MAX_BOOKKEEPING_RECORDS_PER_TURN = 6


def get_max_game_moves(
    board_type: BoardType,
    num_players: int,
    rings_per_player_override: int | None = None,
) -> int:
    """Upper bound on the number of move records in any legal game.

    A host move cap at or above this value can never cut a legal game short,
    so every game ends by the rules with exactly one winner.

    Proof sketch (progress measure, COMPACT_RULES.md section 9, tightened):

    * Let phi = 2 * collapsed cells + markers + eliminated rings. A cell holds
      at most one of a marker or a collapsed space, so 2C + M <= 2N, and
      E <= R (all rings in the game), giving phi <= 2N + R.
    * phi never decreases, and every board-changing action raises it by at
      least 1: a move or capture segment leaves a departure marker (+1; a
      landing on a marker trades one marker for one eliminated ring, +0);
      collapsing a line or region turns markers or empty cells into territory
      (+1 or +2 per cell); every ring elimination is +1; a recovery slide pays
      a buried ring (+1). So there are at most phi_max such actions.
    * Every other record is either attached to one of those actions (a
      placement is always followed by a move of the placed stack; a line or
      region choice precedes its collapse), at most one per action, or is one
      of at most MAX_BOOKKEEPING_RECORDS_PER_TURN bookkeeping records in a
      turn.
    * A turn that leaves the board unchanged can only be taken by a player
      who controls no stack. A player who controls a stack must move, place
      and move, or remove a cap, all of which raise phi. If no player
      controls a stack, a player who can place must place and move, and if
      nobody can, the game is a global stalemate and ends. So among any
      num_players consecutive turns at least one raises phi, and the game
      has at most num_players * (phi_max + 1) turns.
    * Plus at most one swap_sides and one resign/timeout record.

    Total: 2 * phi_max + MAX_BOOKKEEPING_RECORDS_PER_TURN * turns_max + 2.
    For square8 2-player this is 2,310 records; real games use 50-300.
    """
    cfg = BOARD_CONFIGS[board_type]
    rings_per_player = rings_per_player_override or cfg.rings_per_player
    phi_max = 2 * cfg.total_spaces + num_players * rings_per_player
    turns_max = num_players * (phi_max + 1)
    return 2 * phi_max + MAX_BOOKKEEPING_RECORDS_PER_TURN * turns_max + 2


def host_move_cap(
    requested: int | None,
    board_type: BoardType,
    num_players: int,
    *,
    allow_early_cutoff: bool = False,
) -> int:
    """A game loop's move cap, never below the proven maximum game length.

    ``allow_early_cutoff`` keeps a lower cap on purpose (tests, partial games).
    """
    if allow_early_cutoff and requested is not None:
        return int(requested)
    return max(int(requested or 0), get_max_game_moves(board_type, num_players))


def max_game_moves_for_state(state: GameState) -> int:
    """get_max_game_moves for the board, player count and ring supply of a game.

    Also accepts a mutable state (anything with ``to_immutable()``).
    """
    if not hasattr(state, "board") and hasattr(state, "to_immutable"):
        state = state.to_immutable()
    rings_on_board = sum(stack.stack_height for stack in state.board.stacks.values())
    total_rings = rings_on_board + sum(p.rings_in_hand + p.eliminated_rings for p in state.players)
    num_players = max(1, len(state.players))
    rings_per_player = max(1, -(-total_rings // num_players))
    return get_max_game_moves(state.board_type, num_players, rings_per_player)


def effective_move_cap(requested: int | None, state: GameState) -> int:
    """A host move cap raised, if needed, to the proven maximum game length.

    Game loops call this so that no configured cap can end a legal game
    before the rules do.
    """
    bound = max_game_moves_for_state(state)
    return bound if requested is None else max(int(requested), bound)


def uses_land_target(rules_options: dict | None) -> bool:
    """Whether a game has the land target of RR-CANON-R064. ``territoryRules`` is its older name."""
    rules = rules_options or {}
    return rules.get("landTarget") == "alone" or rules.get("territoryRules") == "land-target"


def get_territory_victory_minimum(board_type: BoardType, num_players: int, rules_options: dict | None = None) -> int:
    """
    Calculate the minimum territory required for victory.

    Per RR-CANON-R062-v2:
    territoryVictoryMinimum = floor(totalSpaces / numPlayers) + 1

    Victory also requires more territory than all opponents combined.
    This dual-condition rule makes territory victory more achievable in
    multiplayer games while maintaining balance.

    ``landSpaces`` replaces that number. With ``landTarget: alone`` (RR-CANON-R064) the minimum is
    enough by itself, and without ``landSpaces`` it is more than 2 / (players + 2) of the board.

    Args:
        board_type: The board type.
        num_players: Number of players in the game.
        rules_options: The game's rules.

    Returns:
        Minimum territory spaces required for victory consideration.
    """
    total_spaces = BOARD_CONFIGS[board_type].total_spaces
    spaces = (rules_options or {}).get("landSpaces")
    if spaces is not None:
        return spaces
    if uses_land_target(rules_options):
        return 2 * total_spaces // (num_players + 2) + 1
    return (total_spaces // num_players) + 1


def get_state_territory_victory_minimum(state) -> int:
    """Territory minimum for an existing game state.

    Uses the state's ``territory_victory_minimum`` when it is set (TS-created
    states always send it) and otherwise derives it from the board and the
    number of players. Falling back to the legacy 2-player
    ``territory_victory_threshold`` instead made 3-4 player games need about
    half the board (33 of 64 on square8 instead of 22 or 17).
    """
    minimum = getattr(state, "territory_victory_minimum", None)
    if isinstance(minimum, int):
        return minimum
    legacy = getattr(state, "territory_victory_threshold", None)
    try:
        derived = get_territory_victory_minimum(
            state.board.type, len(state.players), getattr(state, "rules_options", None)
        )
    except (KeyError, TypeError):
        return legacy
    # The legacy field is floor(N/2)+1, never below the derived minimum, so
    # taking the smaller keeps deliberately lowered thresholds (custom or test
    # states) and fixes 3-4 player games.
    return min(derived, legacy) if isinstance(legacy, int) else derived


def territory_winner(state: GameState) -> int | None:
    """The player who wins by territory (RR-CANON-R062-v2): the minimum, and more than all others together.

    With the land target (RR-CANON-R064) the minimum is enough.
    A seat that left cannot win, but its territory still counts against the others.
    """
    from app.rules.recorded_departure import departed_seats

    minimum = get_state_territory_victory_minimum(state)
    if len(state.board.collapsed_spaces) < minimum:
        return None
    counts = Counter(state.board.collapsed_spaces.values())
    departures = departed_seats(state)
    alone = uses_land_target(state.rules_options)
    for player in state.players:
        own = counts[player.player_number]
        others = sum(counts[p.player_number] for p in state.players) - own
        if player.player_number not in departures and own >= minimum and (alone or own > others):
            return player.player_number
    return None


def get_territory_victory_threshold(board_type: BoardType) -> int:
    """
    DEPRECATED: Use get_territory_victory_minimum() with num_players.

    Legacy >50% threshold for 2-player games and backward compatibility.

    Per RR-CANON-R062 (legacy):
    territoryVictoryThreshold = floor(totalSpaces / 2) + 1
    """
    total_spaces = BOARD_CONFIGS[board_type].total_spaces
    return (total_spaces // 2) + 1


def get_rings_per_player(
    board_type: BoardType,
    override: int | None = None,
) -> int:
    """
    Return the starting ring supply per player for the given board type.

    Per BOARD_CONFIGS:
    - square8: 18
    - square10: 36
    - square19: 72
    - hex8: 18
    - hexagonal: 96

    Args:
        board_type: The board type.
        override: Optional override for rings per player (for experiments).
    """
    if override is not None:
        return override
    return BOARD_CONFIGS[board_type].rings_per_player


def get_board_size(board_type: BoardType) -> int:
    """
    Return the board size (embedding grid dimension) for the given board type.

    Per BOARD_CONFIGS, size = bounding box for hex boards (2*radius + 1):
    - square8: 8
    - square10: 10
    - square19: 19
    - hex8: 9 (bounding box for radius=4)
    - hexagonal: 25 (bounding box for radius=12)

    To derive the radius for hex boards: radius = (size - 1) // 2
    """
    return BOARD_CONFIGS[board_type].size


def get_total_spaces(board_type: BoardType) -> int:
    """
    Return the total number of spaces for the given board type.

    Per BOARD_CONFIGS:
    - square8: 64
    - square10: 100
    - square19: 361
    - hex8: 61
    - hexagonal: 469
    """
    return BOARD_CONFIGS[board_type].total_spaces


class BoardView(Protocol):
    """Minimal interface for board access needed by core validators."""
    def is_valid_position(self, pos: Position) -> bool: ...
    def is_collapsed_space(self, pos: Position) -> bool: ...
    # Returns RingStack-like
    def get_stack_at(self, pos: Position) -> object | None: ...
    def get_marker_owner(self, pos: Position) -> int | None: ...


def calculate_cap_height(rings: list[int]) -> int:
    """
    Calculate the cap height of a stack.
    Mirrors core.ts:calculateCapHeight
    """
    if not rings:
        return 0

    controlling_player = rings[-1]
    height = 0
    for r in reversed(rings):
        if r == controlling_player:
            height += 1
        else:
            break
    return height


def calculate_distance(
    board_type: BoardType, from_pos: Position, to_pos: Position
) -> int:
    """
    Calculate distance between two positions.
    Mirrors core.ts:calculateDistance
    """
    if board_type in (BoardType.HEXAGONAL, BoardType.HEX8):
        dx = to_pos.x - from_pos.x
        dy = to_pos.y - from_pos.y
        from_z = from_pos.z if from_pos.z is not None else -from_pos.x - from_pos.y
        to_z = to_pos.z if to_pos.z is not None else -to_pos.x - to_pos.y
        dz = to_z - from_z
        return (abs(dx) + abs(dy) + abs(dz)) // 2

    dx = abs(to_pos.x - from_pos.x)
    dy = abs(to_pos.y - from_pos.y)
    return max(dx, dy)


def get_path_positions(from_pos: Position, to_pos: Position) -> list[Position]:
    """
    Get all positions along a straight-line path, inclusive.
    Mirrors core.ts:getPathPositions
    """
    path = [from_pos]

    dx = to_pos.x - from_pos.x
    dy = to_pos.y - from_pos.y
    has_z = from_pos.z is not None or to_pos.z is not None
    dz_from = (from_pos.z if from_pos.z is not None else -from_pos.x - from_pos.y) if has_z else 0
    dz_to = (to_pos.z if to_pos.z is not None else -to_pos.x - to_pos.y) if has_z else 0
    dz = dz_to - dz_from if has_z else 0

    steps = max(abs(dx), abs(dy), abs(dz))
    if steps == 0:
        return path

    step_x = dx / steps
    step_y = dy / steps
    step_z = dz / steps

    for i in range(1, steps + 1):
        x = round(from_pos.x + step_x * i)
        y = round(from_pos.y + step_y * i)
        pos_kwargs = {"x": x, "y": y}
        # Mirror TS: include z whenever either endpoint carries z, inferring
        # z = -x - y cleanly for mixed 2D/3D hex endpoints while preserving
        # pure 2D square paths (no z=0 pollution).
        if has_z:
            z = round(dz_from + step_z * i)
            pos_kwargs["z"] = z
        path.append(Position(**pos_kwargs))

    return path


def summarize_board(board: BoardState) -> dict[str, list[str]]:
    """
    Build a lightweight, order-independent summary of a BoardState.
    Mirrors core.ts:summarizeBoard
    """
    stacks = []
    for key, stack in board.stacks.items():
        stacks.append(
            f"{key}:{stack.controlling_player}:"
            f"{stack.stack_height}:{stack.cap_height}"
        )
    stacks.sort()

    markers = []
    for key, marker in board.markers.items():
        markers.append(f"{key}:{marker.player}")
    markers.sort()

    collapsed_spaces = []
    for key, owner in board.collapsed_spaces.items():
        collapsed_spaces.append(f"{key}:{owner}")
    collapsed_spaces.sort()

    return {
        "stacks": stacks,
        "markers": markers,
        "collapsedSpaces": collapsed_spaces
    }


def compute_progress_snapshot(state: GameState) -> dict[str, int]:
    """
    Compute the canonical S-invariant snapshot for a given GameState.

    Mirrors src/shared/engine/core.ts:computeProgressSnapshot:

      S = M + C + E
        - M = markers.size
        - C = collapsedSpaces.size
        - E = totalRingsEliminated, falling back to the sum of
          board.eliminatedRings when needed.
    """
    markers = len(state.board.markers)
    collapsed = len(state.board.collapsed_spaces)

    # Align with the TS implementation: prefer the aggregated
    # total_rings_eliminated field when it is present, but fall back
    # to the board-level eliminated_rings summary when it is not.
    eliminated_from_board = sum(state.board.eliminated_rings.values())
    eliminated = state.total_rings_eliminated if state.total_rings_eliminated is not None else eliminated_from_board

    S = markers + collapsed + eliminated
    return {
        "markers": markers,
        "collapsed": collapsed,
        "eliminated": eliminated,
        "S": S,
    }


def count_rings_in_play_for_player(
    state: GameState,
    player_number: int,
) -> int:
    """
    Count all rings of a given player's colour that are currently in play.

    Mirrors the TypeScript core.countRingsInPlayForPlayer helper:

    - Iterate all stacks on the board and count rings whose value equals
      ``player_number`` (including buried rings, not just the cap).
    - Add the player's rings_in_hand, if present in ``state.players``.
    """
    rings_on_board = 0
    for stack in state.board.stacks.values():
        # Rings are stored bottom→top as player numbers.
        for ring_owner in stack.rings:
            if ring_owner == player_number:
                rings_on_board += 1

    rings_in_hand = 0
    for player in state.players:
        if player.player_number == player_number:
            rings_in_hand = player.rings_in_hand
            break

    return rings_on_board + rings_in_hand


def infer_total_rings_in_play(
    players: Sequence[Player],
    board: BoardState,
) -> int:
    """Infer canonical total_rings_in_play from hands plus board stacks."""
    return sum(player.rings_in_hand for player in players) + sum(
        len(stack.rings) for stack in board.stacks.values()
    )


def hash_game_state(state: GameState) -> str:
    """Ordered fingerprint in TypeScript top-first order. See core.ts."""
    active = state.game_status == GameStatus.ACTIVE
    required = "-"
    if active and state.current_phase == "movement":
        required = state.must_move_from_stack_key or "-"
    chain = "-"
    if active and state.current_phase == "chain_capture" and state.chain_capture_state:
        chain = state.chain_capture_state.current_position.to_key()
    ordered = sorted(
        f"{key}=" + ",".join(map(str, reversed(stack.rings)))
        for key, stack in state.board.stacks.items()
    )
    cursor = f"rings-v2:{state.board_type.value}:{state.winner or 0}:{required}:{chain}"
    return "#".join((legacy_game_fingerprint(state), cursor, "|".join(ordered)))


def legacy_game_fingerprint(state: GameState) -> str:
    """
    Read-only v1 format for interpreting archived evidence.
    Mirrors core.ts:legacyFingerprintGameState
    """
    board_summary = summarize_board(state.board)

    players_meta_list = [
        f"{p.player_number}:{p.rings_in_hand}:"
        f"{p.eliminated_rings}:{p.territory_spaces}"
        for p in state.players
    ]
    players_meta_list.sort()
    players_meta = "|".join(players_meta_list)

    # Ensure we use the string value of enums
    current_phase = (
        state.current_phase.value
        if hasattr(state.current_phase, "value")
        else state.current_phase
    )
    game_status = (
        state.game_status.value
        if hasattr(state.game_status, "value")
        else state.game_status
    )

    # For terminal states, currentPlayer/currentPhase are host-local
    # metadata and not semantically meaningful. Canonicalise them so
    # that engines which differ only in their choice of terminal
    # phase/player still produce identical fingerprints.
    # Note: 'game_over' is the canonical terminal phase as of RR-PARITY-FIX-2024-12.
    is_terminal = game_status in {
        GameStatus.COMPLETED.value,
        GameStatus.ABANDONED.value,
    }
    meta_player = 0 if is_terminal else state.current_player
    meta_phase = "game_over" if is_terminal else current_phase

    # RR-PARITY-FIX-2025-12-21: Include pendingLineRewardElimination in hash
    # to detect ANM divergence between TS and Python. This flag affects
    # has_phase_local_interactive_move in LINE_PROCESSING phase.
    pending_line = "1" if getattr(state, "pending_line_reward_elimination", False) else "0"

    meta = f"{meta_player}:{meta_phase}:{game_status}:{pending_line}"
    if (getattr(state, "rules_options", None) or {}).get("turnProtocol") == "explicit-v2":
        evidence = "/".join(",".join(map(str, row)) for row in state.turn_evidence or [])
        meta += f":v2:{state.lps_rounds_required}:{evidence}"
        if (state.rules_options or {}).get("departureProtocol") == "r185-v1":
            meta += ":r185:" + ",".join(f"{m.player}-{m.type.value}" for m in state.move_history
                                         if m.type.value in ("resign", "timeout"))
    elif (getattr(state, "rules_options", None) or {}).get("departureProtocol") == "play-on-v1" and len(state.players) > 2:
        # Who left decides who can still win, and nothing on the board shows it.
        left = [f"{m.player}-{m.type.value}" for m in state.move_history if m.type.value in ("resign", "timeout")]
        if left:
            meta += ":left:" + ",".join(left)
    scoring = (getattr(state, "rules_options", None) or {}).get("scoring")
    if scoring and state.turn_points:
        points = ",".join(map(str, state.turn_points.points))
        meta += f":{scoring}:{points}:{state.turn_points.rings_at_turn_start}"
        if state.turn_points.stack_at_turn_start is not None:
            meta += f":stack-{str(state.turn_points.stack_at_turn_start).lower()}"
    count = getattr(state, "real_moves", None)
    if count:
        meta += f":real:{','.join(map(str, count.idle))}:{count.solo}:{count.solo_turns}:{count.turn or ''}"
    if state.board.left_rings:
        meta += f":left-{','.join(sorted(state.board.left_rings))}"

    return "#".join(
        [
            meta,
            players_meta,
            "|".join(board_summary["stacks"]),
            "|".join(board_summary["markers"]),
            "|".join(board_summary["collapsedSpaces"]),
        ]
    )


# ═══════════════════════════════════════════════════════════════════════════
# RECOVERY HELPERS (RR-CANON-R110–R115)
# Mirrors src/shared/engine/playerStateHelpers.ts
# ═══════════════════════════════════════════════════════════════════════════


def player_controls_any_stack(board: BoardState, player_number: int) -> bool:
    """
    Check if a player controls any stacks on the board.

    A player controls a stack when their ring is on top (the controlling player).
    """
    return any(stack.controlling_player == player_number for stack in board.stacks.values())


def player_has_markers(board: BoardState, player_number: int) -> bool:
    """
    Check if a player owns any markers on the board.

    Mirrors TS playerStateHelpers.ts:playerHasMarkers
    """
    return any(marker.player == player_number for marker in board.markers.values())


def count_buried_rings(board: BoardState, player_number: int) -> int:
    """
    Count buried rings for a player.

    A buried ring is a ring of the player's colour that is in an opponent-
    controlled stack (not the top ring). These are used for recovery action
    costs per RR-CANON-R113.

    Mirrors TS playerStateHelpers.ts:countBuriedRings
    """
    count = 0
    for stack in board.stacks.values():
        # Only count rings in opponent-controlled stacks
        if stack.controlling_player == player_number:
            continue

        # Count rings belonging to this player (excluding top ring)
        for i in range(len(stack.rings) - 1):
            if stack.rings[i] == player_number:
                count += 1

    return count


def has_buried_ring(board: BoardState, player_number: int) -> bool:
    """Whether one of the player's rings lies below the top of any stack, an own one included."""
    return any(player_number in stack.rings[:-1] for stack in board.stacks.values())


def is_eligible_for_recovery(state: GameState, player_number: int) -> bool:
    """
    Check if a player is eligible for recovery action.

    A player is eligible per RR-CANON-R110 if:
    - They control no stacks
    - They own at least one marker
    - They have at least one buried ring

    Without ``rulesOptions.recovery`` the rings in hand do not matter: such a player may record
    skip_placement in ring_placement and then use recovery in movement. With it, some games
    also need that no ring can be placed, and some allow recovery with stacks (RulesOptions in
    src/shared/types/game.ts explains the values).

    Mirrors TS playerStateHelpers.ts:isEligibleForRecovery
    """
    player = next((p for p in state.players if p.player_number == player_number), None)
    if (
        player is None
        or not player_has_markers(state.board, player_number)
        or not has_buried_ring(state.board, player_number)
    ):
        return False

    rule = (getattr(state, "rules_options", None) or {}).get("recovery")
    if player_controls_any_stack(state.board, player_number):
        # A ring placed in this turn has to move, so the hand was not empty when the turn began.
        return (
            rule in ("empty-hand", "empty-hand-or-no-stack")
            and player.rings_in_hand == 0
            and state.must_move_from_stack_key is None
        )
    if not rule or rule == "empty-hand-or-no-stack":
        return True
    from app.rules.global_actions import has_global_placement_action

    return not has_global_placement_action(state, player_number)
