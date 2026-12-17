"""A serialized player with 0 rings in hand must load with 0.

deserialize_player used `data.get("ringsInHand") or default`, so a real 0
was read as missing and became 18 (contract vectors, replay and training
data conversion all load states this way).
"""
from app.rules.serialization import deserialize_player


def test_zero_rings_in_hand_is_kept():
    p = deserialize_player({"playerNumber": 2, "ringsInHand": 0, "eliminatedRings": 0,
                            "territorySpaces": 0}, 1)
    assert p.rings_in_hand == 0
    assert p.eliminated_rings == 0
    assert p.player_number == 2


def test_snake_case_zero_is_kept():
    p = deserialize_player({"player_number": 1, "rings_in_hand": 0}, 0)
    assert p.rings_in_hand == 0


def test_missing_fields_use_defaults():
    p = deserialize_player({}, 2)
    assert p.player_number == 3
    assert p.rings_in_hand == 18
