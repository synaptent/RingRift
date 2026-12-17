from app.rules.history_contract import validate_canonical_move
from scripts.check_ts_python_replay_parity import StateSummary, recorded_outcome_mismatches


def test_terminal_phase_rejects_actions_including_unknown_types():
    for name in ("place_ring", "no_territory_action", "forced_elimination", "unknown"):
        assert not validate_canonical_move("game_over", name).ok


def test_completed_record_needs_the_same_terminal_winner():
    meta = {"winner": 1, "game_status": "completed"}
    final = StateSummary(7, 1, "game_over", "completed", "hash", winner=1)
    assert not recorded_outcome_mismatches(meta, final)
    final.winner = 2
    assert recorded_outcome_mismatches(meta, final) == ["recorded_winner"]
    final.winner = None
    final.game_status = "active"
    assert set(recorded_outcome_mismatches(meta, final)) == {"recorded_winner", "terminal_status"}


def test_out_of_hand_still_has_a_move_after_required_no_placement():
    from app.models import Position, RingStack
    from app.training.initial_state import create_initial_state
    from app.rules.global_actions import is_anm_state, has_phase_local_interactive_move
    state = create_initial_state()
    state.players[0].rings_in_hand = 0
    pos = Position(x=3, y=3)
    state.board.stacks[pos.to_key()] = RingStack(
        position=pos, rings=[1], stackHeight=1, capHeight=1, controllingPlayer=1
    )
    assert has_phase_local_interactive_move(state, 1)
    assert not is_anm_state(state)
    assert state.current_phase.value == "ring_placement"
    assert not state.move_history
