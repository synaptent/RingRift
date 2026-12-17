from datetime import datetime

from app.ai.move_cache import cache_moves, get_cached_moves
from app.models import (
    BoardState,
    BoardType,
    ChainCaptureState,
    GamePhase,
    GameState,
    GameStatus,
    Move,
    MoveType,
    Player,
    Position,
    TimeControl,
)


def _make_state(
    *,
    board_type: BoardType = BoardType.SQUARE8,
    board_size: int = 8,
    max_players: int = 2,
    zobrist_hash: int = 12345,
    must_move_from_stack_key: str | None = None,
    rules_options: dict | None = None,
    chain_capture_state: ChainCaptureState | None = None,
    current_phase: GamePhase = GamePhase.RING_PLACEMENT,
) -> GameState:
    # Keep all non-target key fields equal across independent states.
    now = datetime(2026, 1, 1)
    board = BoardState(type=board_type, size=board_size)
    players = [
        Player(
            id=f"p{i}",
            username=f"P{i}",
            type="ai",
            playerNumber=i,
            isReady=True,
            timeRemaining=600,
            aiDifficulty=None,
            ringsInHand=20,
            eliminatedRings=0,
            territorySpaces=0,
        )
        for i in range(1, max_players + 1)
    ]

    return GameState(
        id="move-cache-key-test",
        boardType=board_type,
        rngSeed=None,
        board=board,
        players=players,
        currentPhase=current_phase,
        currentPlayer=1,
        moveHistory=[],
        timeControl=TimeControl(initialTime=600, increment=0, type="blitz"),
        spectators=[],
        gameStatus=GameStatus.ACTIVE,
        winner=None,
        createdAt=now,
        lastMoveAt=now,
        isRated=False,
        maxPlayers=max_players,
        totalRingsInPlay=40,
        totalRingsEliminated=0,
        victoryThreshold=21,
        territoryVictoryThreshold=33,
        chainCaptureState=chain_capture_state,
        mustMoveFromStackKey=must_move_from_stack_key,
        zobristHash=zobrist_hash,
        rulesOptions=rules_options,
    )


def test_move_cache_key_includes_must_move_from_stack_key() -> None:
    state_a = _make_state(must_move_from_stack_key="A1", zobrist_hash=999)
    state_b = _make_state(must_move_from_stack_key="B2", zobrist_hash=999)

    cache_moves(state_a, 1, ["m"])
    assert get_cached_moves(state_a, 1) == ["m"]
    assert get_cached_moves(state_b, 1) is None


def test_move_cache_key_includes_rules_options() -> None:
    state_with_swap = _make_state(rules_options={"swapRuleEnabled": True}, zobrist_hash=111)
    state_without_swap = _make_state(rules_options={"swapRuleEnabled": False}, zobrist_hash=111)

    cache_moves(state_with_swap, 1, ["m"])
    assert get_cached_moves(state_with_swap, 1) == ["m"]
    assert get_cached_moves(state_without_swap, 1) is None


def test_move_cache_key_includes_board_geometry_even_with_same_zobrist() -> None:
    square8 = _make_state(board_type=BoardType.SQUARE8, board_size=8, zobrist_hash=777)
    square19 = _make_state(board_type=BoardType.SQUARE19, board_size=19, zobrist_hash=777)

    cache_moves(square8, 1, ["m"])
    assert get_cached_moves(square8, 1) == ["m"]
    assert get_cached_moves(square19, 1) is None


def test_move_cache_key_includes_max_players() -> None:
    two_player = _make_state(max_players=2, zobrist_hash=4242)
    three_player = _make_state(max_players=3, zobrist_hash=4242)

    cache_moves(two_player, 1, ["m"])
    assert get_cached_moves(two_player, 1) == ["m"]
    assert get_cached_moves(three_player, 1) is None


def test_move_cache_key_includes_player_meta() -> None:
    base = _make_state(zobrist_hash=31337)
    p1 = base.players[0].model_copy(update={"rings_in_hand": 0})
    changed = base.model_copy(update={"players": [p1, *base.players[1:]]})

    cache_moves(base, 1, ["m"])
    assert get_cached_moves(base, 1) == ["m"]
    assert get_cached_moves(changed, 1) is None


def test_move_cache_bypasses_chain_capture_state() -> None:
    chain_state = ChainCaptureState(
        playerNumber=1,
        startPosition={"x": 0, "y": 0},
        currentPosition={"x": 0, "y": 0},
        segments=[],
        availableMoves=[],
        visitedPositions=[],
    )

    state = _make_state(zobrist_hash=999, chain_capture_state=chain_state)
    cache_moves(state, 1, ["m"])
    assert get_cached_moves(state, 1) is None


def test_move_cache_bypasses_decision_phases() -> None:
    for phase in (GamePhase.LINE_PROCESSING, GamePhase.TERRITORY_PROCESSING):
        state = _make_state(zobrist_hash=123, current_phase=phase)
        cache_moves(state, 1, ["m"])
        assert get_cached_moves(state, 1) is None


def test_move_cache_key_includes_last_move_signature() -> None:
    """Last-move metadata affects some decision-phase move surfaces."""
    now = datetime.now()
    base = _make_state(zobrist_hash=2024)

    move_a = Move(
        id="m1",
        type=MoveType.PLACE_RING,
        player=1,
        to=Position(x=0, y=0),
        timestamp=now,
        thinkTime=0,
        moveNumber=1,
    )
    move_b = Move(
        id="m1b",
        type=MoveType.SKIP_PLACEMENT,
        player=1,
        to=Position(x=0, y=0),
        timestamp=now,
        thinkTime=0,
        moveNumber=1,
    )

    state_a = base.model_copy(update={"move_history": [move_a]})
    state_b = base.model_copy(update={"move_history": [move_b]})

    cache_moves(state_a, 1, ["m"])
    assert get_cached_moves(state_a, 1) == ["m"]
    assert get_cached_moves(state_b, 1) is None


def test_move_cache_bypasses_territory_phase_due_to_turn_context() -> None:
    """Territory-processing move surfaces depend on turn context; cache is bypassed."""
    now = datetime.now()
    base = _make_state(zobrist_hash=2025).model_copy(
        update={
            "current_phase": GamePhase.TERRITORY_PROCESSING,
            "current_player": 1,
        }
    )

    last_move = Move(
        id="t1",
        type=MoveType.CHOOSE_TERRITORY_OPTION,
        player=1,
        to=Position(x=0, y=0),
        timestamp=now,
        thinkTime=0,
        moveNumber=2,
    )

    with_recovery = base.model_copy(
        update={
            "move_history": [
                Move(
                    id="r1",
                    type=MoveType.RECOVERY_SLIDE,
                    player=1,
                    to=Position(x=1, y=1),
                    timestamp=now,
                    thinkTime=0,
                    moveNumber=1,
                ),
                last_move,
            ]
        }
    )
    without_recovery = base.model_copy(
        update={
            "move_history": [
                Move(
                    id="mv1",
                    type=MoveType.MOVE_STACK,
                    player=1,
                    from_pos=Position(x=1, y=1),
                    to=Position(x=2, y=2),
                    timestamp=now,
                    thinkTime=0,
                    moveNumber=1,
                ),
                last_move,
            ]
        }
    )

    cache_moves(with_recovery, 1, ["m"])
    assert get_cached_moves(with_recovery, 1) is None
    assert get_cached_moves(without_recovery, 1) is None

def _colliding_walks():
    # Distinct stacks with the same piece counts collide in slot 909639
    # of the current Zobrist table. Both stacks have legal landings.
    from app.core.zobrist import ZobristHash
    from app.models import RingStack
    from app.training.initial_state import create_initial_state

    states = []
    for at, rings, cap in (
        (Position(x=11, y=8), [2, 1, 1, 1], 3),
        (Position(x=16, y=14), [1, 1, 2, 1], 1),
    ):
        state = create_initial_state(BoardType.SQUARE19)
        state.current_phase = GamePhase.MOVEMENT
        state.players[0].rings_in_hand -= 3
        state.players[1].rings_in_hand -= 1
        state.board.stacks[at.to_key()] = RingStack(
            position=at, rings=rings, stackHeight=len(rings), capHeight=cap, controllingPlayer=1,
        )
        state.zobrist_hash = ZobristHash().compute_initial_hash(state)
        states.append(state)
    b = states[1]
    b.id = states[0].id
    b.last_move_at = states[0].last_move_at
    return states


def test_move_cache_checks_the_board_on_a_zobrist_collision():
    from app.game_engine import GameEngine

    a, b = _colliding_walks()
    assert a.zobrist_hash == b.zobrist_hash
    GameEngine.clear_cache()
    assert {m.from_pos.to_key() for m in GameEngine.get_valid_moves(a, 1)} == {"11,8"}
    assert {m.from_pos.to_key() for m in GameEngine.get_valid_moves(b, 1)} == {"16,14"}
    assert {m.from_pos.to_key() for m in GameEngine.get_valid_moves(a, 1)} == {"11,8"}


def test_cache_owned_choices_survive_ordering_and_filtering():
    from app.ai.move_cache import MoveCache

    state = _make_state()
    supplied = ["a", "b", "c"]
    cache = MoveCache(2)
    cache.put(state, 1, supplied)
    supplied.pop()
    assert cache.get(state, 1) == ["a", "b", "c"]
    cache.get(state, 1).reverse()
    assert cache.get(state, 1) == ["a", "b", "c"]


def test_zero_capacity_disables_move_cache():
    from app.ai.move_cache import MoveCache

    cache = MoveCache(0)
    state = _make_state()
    cache.put(state, 1, ["one"])
    assert cache.get(state, 1) is None
    assert cache.stats()["size"] == 0


def test_refresh_at_capacity_preserves_other_entries():
    from app.ai.move_cache import MoveCache

    a = _make_state(must_move_from_stack_key="0,0")
    b = _make_state(must_move_from_stack_key="1,1")
    cache = MoveCache(2)
    cache.put(a, 1, ["a"])
    cache.put(b, 1, ["b"])
    cache.put(b, 1, ["refreshed"])
    assert cache.get(a, 1) == ["a"]
    assert cache.get(b, 1) == ["refreshed"]


def test_cached_choices_never_bypass_the_heuristic_rules_adapter(monkeypatch):
    from app.ai.heuristic_ai import HeuristicAI
    from app.game_engine import GameEngine
    from app.models import AIConfig

    state = _make_state()
    interactive = GameEngine.get_valid_moves(state, 1)
    assert len(interactive) > 1
    ai = HeuristicAI(1, AIConfig(difficulty=2, randomness=1.0, rng_seed=20))
    monkeypatch.setattr(ai, "get_valid_moves", lambda _: [])
    assert ai.select_move(state) is None


def test_cache_never_lends_a_move_timestamp_to_another_request():
    from app.ai.move_cache import MoveCache

    state = _make_state()
    cache = MoveCache()
    cache.put(state, 1, ["original"])
    later = state.model_copy(update={"last_move_at": datetime(2026, 1, 2)})
    assert cache.get(later, 1) is None
    assert cache.get(state.model_copy(update={"id": "unrelated"}), 1) is None
    assert cache.get(state, 1) == ["original"]


def test_same_collision_does_not_reuse_another_stacks_search_value():
    from app.ai.tt_key import tt_key
    from app.rules.mutable_state import MutableGameState

    a, b = _colliding_walks()
    h = a.zobrist_hash
    assert tt_key(a, h) != tt_key(b, h)
    assert tt_key(MutableGameState.from_immutable(a), h) == tt_key(a, h)
    assert tt_key(MutableGameState.from_immutable(b), h) == tt_key(b, h)
