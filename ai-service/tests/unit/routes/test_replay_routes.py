"""Comprehensive tests for replay API routes.

Tests all endpoints in app/routes/replay.py including:
- GET /api/replay/games (list with filters)
- GET /api/replay/games/{game_id} (single game with players)
- GET /api/replay/games/{game_id}/moves (move records)
- GET /api/replay/games/{game_id}/state (state reconstruction)
- GET /api/replay/games/{game_id}/choices (player choices)
- GET /api/replay/stats (database statistics)
- POST /api/replay/games (store game from sandbox)

Uses FastAPI TestClient and pytest fixtures for comprehensive coverage.
"""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.db.game_replay import GameReplayDB
from app.game_engine import GameEngine
from app.models import (
    BoardType,
    GamePhase,
    GameState,
    GameStatus,
    Move,
    MoveType,
    Position,
    RingStack,
)
from app.routes.replay import _validate_replay_sequence, reset_replay_db, router
from app.training.initial_state import create_initial_state


def _build_legal_move_sequence(
    initial_state: GameState,
    move_count: int,
    *,
    swap: bool = False,
) -> tuple[list[Move], GameState]:
    """Generate a canonical move sequence including required bookkeeping moves."""
    state = initial_state.model_copy(deep=True)
    moves: list[Move] = []

    for index in range(move_count):
        if state.game_status == GameStatus.COMPLETED:
            break
        legal_moves = GameEngine.get_valid_moves(state, state.current_player)
        if legal_moves:
            base_move = legal_moves[0]
            if swap:
                base_move = next((m for m in legal_moves if m.type == MoveType.SWAP_SIDES), base_move)
        else:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            assert requirement is not None, f"No legal or bookkeeping move at step {index + 1}"
            synthesized = GameEngine.synthesize_bookkeeping_move(requirement, state)
            assert synthesized is not None, f"Failed to synthesize bookkeeping move at step {index + 1}"
            base_move = synthesized

        move = base_move.model_copy(
            update={
                "id": f"m{index + 1}",
                "move_number": index + 1,
                "timestamp": datetime.now(),
            }
        )
        moves.append(move)
        state = GameEngine.apply_move(state, move, trace_mode=True)

    return moves, state


def _moves_payload(moves: list[Move]) -> list[dict[str, Any]]:
    """Serialize moves for replay route POST payloads."""
    return [move.model_dump(mode="json", by_alias=True) for move in moves]


@pytest.fixture
def temp_db_path():
    """Create a temporary database file for testing."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    yield db_path
    # Cleanup
    if os.path.exists(db_path):
        os.unlink(db_path)
    # Also clean up WAL and SHM files if they exist
    for ext in ["-wal", "-shm"]:
        wal_path = db_path + ext
        if os.path.exists(wal_path):
            os.unlink(wal_path)


@pytest.fixture
def db(temp_db_path):
    """Create a GameReplayDB instance for testing."""
    with GameReplayDB(temp_db_path, enforce_canonical_history=False) as replay_db:
        yield replay_db


@pytest.fixture
def test_app(temp_db_path):
    """Create a test FastAPI app with the replay router."""
    app = FastAPI()
    app.include_router(router)

    # Set the database path for the router
    os.environ["GAME_REPLAY_DB_PATH"] = temp_db_path

    # Reset the global DB instance to pick up the new path
    reset_replay_db()

    yield app

    # Cleanup
    reset_replay_db()
    if "GAME_REPLAY_DB_PATH" in os.environ:
        del os.environ["GAME_REPLAY_DB_PATH"]


@pytest.fixture
def client(test_app):
    """Create a test client."""
    return TestClient(test_app)


@pytest.fixture
def sample_game_state() -> GameState:
    """Create a minimal valid game state for testing."""
    return create_initial_state(board_type=BoardType.SQUARE8, num_players=2)


@pytest.fixture
def sample_completed_game_state(sample_game_state) -> GameState:
    """Create a completed game state."""
    state = sample_game_state.model_copy(deep=True)
    state.game_status = GameStatus.COMPLETED
    state.winner = 1
    state.players[0].eliminated_rings = 5
    state.players[1].eliminated_rings = 3
    return state


@pytest.fixture
def populated_db(db):
    """Create a database with sample games for testing."""
    # Game 1: Completed hex8 2-player game
    initial_state_1 = create_initial_state(board_type=BoardType.HEX8, num_players=2)
    moves_1, replayed_state_1 = _build_legal_move_sequence(initial_state_1, move_count=5)
    final_state_1 = replayed_state_1.model_copy(deep=True)
    final_state_1.game_status = GameStatus.COMPLETED
    final_state_1.winner = 1

    db.store_game(
        game_id="game-hex8-2p-1",
        initial_state=initial_state_1,
        final_state=final_state_1,
        moves=moves_1,
        metadata={"source": "test", "termination_reason": "ring_elimination"},
    )

    # Game 2: Completed square8 2-player game with more moves
    initial_state_2 = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
    moves_2, replayed_state_2 = _build_legal_move_sequence(initial_state_2, move_count=8)
    final_state_2 = replayed_state_2.model_copy(deep=True)
    final_state_2.game_status = GameStatus.COMPLETED
    final_state_2.winner = 2

    db.store_game(
        game_id="game-square8-2p-1",
        initial_state=initial_state_2,
        final_state=final_state_2,
        moves=moves_2,
        metadata={"source": "selfplay", "termination_reason": "ring_elimination"},
    )

    # Game 3: In-progress square8 3-player game
    initial_state_3 = create_initial_state(board_type=BoardType.SQUARE8, num_players=3)
    moves_3, replayed_state_3 = _build_legal_move_sequence(initial_state_3, move_count=5)

    db.store_game(
        game_id="game-square8-3p-1",
        initial_state=initial_state_3,
        final_state=replayed_state_3,
        moves=moves_3,
        metadata={"source": "test"},
    )

    return db


class TestListGames:
    """Tests for GET /api/replay/games endpoint."""

    def test_list_all_games(self, client, populated_db):
        """Test listing all games without filters."""
        response = client.get("/api/replay/games")
        assert response.status_code == 200

        data = response.json()
        assert "games" in data
        assert "total" in data
        assert "hasMore" in data

        assert data["total"] == 3
        assert len(data["games"]) == 3
        assert data["hasMore"] is False

    def test_list_games_with_board_type_filter(self, client, populated_db):
        """Test filtering games by board type."""
        response = client.get("/api/replay/games?board_type=hex8")
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 1
        assert len(data["games"]) == 1
        assert data["games"][0]["boardType"] == "hex8"

    def test_list_games_with_num_players_filter(self, client, populated_db):
        """Test filtering games by number of players."""
        response = client.get("/api/replay/games?num_players=2")
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 2
        assert all(g["numPlayers"] == 2 for g in data["games"])

    def test_list_games_with_winner_filter(self, client, populated_db):
        """Test filtering games by winner."""
        response = client.get("/api/replay/games?winner=1")
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 1
        assert data["games"][0]["winner"] == 1

    def test_list_games_with_termination_reason_filter(self, client, populated_db):
        """Test filtering games by termination reason."""
        response = client.get("/api/replay/games?termination_reason=ring_elimination")
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 2
        assert all(g["terminationReason"] == "ring_elimination" for g in data["games"])

    def test_list_games_with_source_filter(self, client, populated_db):
        """Test filtering games by source."""
        response = client.get("/api/replay/games?source=selfplay")
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 1
        assert data["games"][0]["source"] == "selfplay"

    def test_list_games_with_min_moves_filter(self, client, populated_db):
        """Test filtering games by minimum move count."""
        response = client.get("/api/replay/games?min_moves=6")
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 1
        assert data["games"][0]["totalMoves"] >= 6

    def test_list_games_with_max_moves_filter(self, client, populated_db):
        """Test filtering games by maximum move count."""
        response = client.get("/api/replay/games?max_moves=5")
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 2
        assert all(g["totalMoves"] <= 5 for g in data["games"])

    def test_list_games_with_multiple_filters(self, client, populated_db):
        """Test combining multiple filters."""
        response = client.get(
            "/api/replay/games?board_type=square8&num_players=2&max_moves=10"
        )
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 1
        assert data["games"][0]["boardType"] == "square8"
        assert data["games"][0]["numPlayers"] == 2

    def test_list_games_pagination_limit(self, client, populated_db):
        """Test pagination with limit."""
        response = client.get("/api/replay/games?limit=2")
        assert response.status_code == 200

        data = response.json()
        assert len(data["games"]) == 2
        assert data["total"] == 3
        assert data["hasMore"] is True

    def test_list_games_pagination_offset(self, client, populated_db):
        """Test pagination with offset."""
        response = client.get("/api/replay/games?limit=2&offset=2")
        assert response.status_code == 200

        data = response.json()
        assert len(data["games"]) == 1
        assert data["total"] == 3
        assert data["hasMore"] is False

    def test_list_games_invalid_num_players(self, client, populated_db):
        """Test invalid num_players parameter."""
        response = client.get("/api/replay/games?num_players=1")
        assert response.status_code == 422  # Validation error

    def test_list_games_invalid_limit(self, client, populated_db):
        """Test invalid limit parameter."""
        response = client.get("/api/replay/games?limit=200")
        assert response.status_code == 422  # Validation error

    def test_list_games_empty_result(self, client, populated_db):
        """Test query that returns no results."""
        response = client.get("/api/replay/games?board_type=hexagonal")
        assert response.status_code == 200

        data = response.json()
        assert data["total"] == 0
        assert len(data["games"]) == 0
        assert data["hasMore"] is False

    def test_list_games_metadata_json_field(self, client, populated_db):
        """Test that metadata JSON is properly decoded."""
        response = client.get("/api/replay/games")
        assert response.status_code == 200

        data = response.json()
        # At least one game should have metadata
        games_with_metadata = [g for g in data["games"] if g.get("metadata")]
        assert len(games_with_metadata) > 0

        # Check metadata structure
        for game in games_with_metadata:
            assert isinstance(game["metadata"], dict)
            assert "source" in game["metadata"]


class TestGetGame:
    """Tests for GET /api/replay/games/{game_id} endpoint."""

    def test_get_existing_game(self, client, populated_db):
        """Test retrieving an existing game."""
        response = client.get("/api/replay/games/game-hex8-2p-1")
        assert response.status_code == 200

        data = response.json()
        assert data["gameId"] == "game-hex8-2p-1"
        assert data["boardType"] == "hex8"
        assert data["numPlayers"] == 2
        assert "players" in data
        assert len(data["players"]) == 2

    @pytest.mark.parametrize(
        "damage",
        ["missing-seat", "shifted-seat", "seat-count", "winner", "winner-without-seats", "negative-winner", "zero"],
    )
    def test_contradictory_game_detail_is_not_returned(self, client, populated_db, damage):
        game_id = "game-square8-3p-1"
        with populated_db._get_conn() as conn:
            if damage == "missing-seat":
                conn.execute("DELETE FROM game_players WHERE game_id=? AND player_number=2", (game_id,))
            elif damage == "shifted-seat":
                conn.execute("UPDATE game_players SET player_number=4 WHERE game_id=? AND player_number=2", (game_id,))
            elif damage == "seat-count":
                conn.execute("DELETE FROM game_players WHERE game_id=?", (game_id,))
                conn.execute("UPDATE games SET num_players=5 WHERE game_id=?", (game_id,))
            else:
                if damage == "winner-without-seats":
                    conn.execute("DELETE FROM game_players WHERE game_id=?", (game_id,))
                winner = {"negative-winner": -1, "zero": 0}.get(damage, 4)
                conn.execute("UPDATE games SET winner=? WHERE game_id=?", (winner, game_id))
            conn.commit()

        response = client.get(f"/api/replay/games/{game_id}")
        assert response.status_code == 409, response.text
        assert set(response.json()) == {"detail"}
        assert game_id not in response.json()["detail"]

    def test_legacy_game_without_player_details_still_opens(self, client, populated_db):
        game_id = "game-hex8-2p-1"
        with populated_db._get_conn() as conn:
            conn.execute("DELETE FROM game_players WHERE game_id=?", (game_id,))
            conn.commit()

        response = client.get(f"/api/replay/games/{game_id}")
        assert response.status_code == 200
        assert response.json()["players"] == []
        assert response.json()["winner"] == 1

    @pytest.mark.parametrize(("count", "winner"), [(2, 2), (3, None), (4, 4)])
    def test_all_seats_survive_detail_lookup(self, client, db, count, winner):
        initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=count)
        moves, final = _build_legal_move_sequence(initial, move_count=5)
        if winner is not None:
            final.game_status = GameStatus.COMPLETED
            final.winner = winner
        db.store_game(game_id="seat-check", initial_state=initial, final_state=final, moves=moves)

        response = client.get("/api/replay/games/seat-check")
        assert response.status_code == 200
        data = response.json()
        assert data["numPlayers"] == count
        assert data["winner"] == winner
        assert [p["playerNumber"] for p in data["players"]] == list(range(1, count + 1))

    def test_get_game_player_details(self, client, populated_db):
        """Test that player details are included."""
        response = client.get("/api/replay/games/game-hex8-2p-1")
        assert response.status_code == 200

        data = response.json()
        players = data["players"]
        assert len(players) == 2

        # Check player structure
        for player in players:
            assert "playerNumber" in player
            assert "playerType" in player
            assert "finalEliminatedRings" in player

    def test_get_nonexistent_game(self, client, populated_db):
        """Test retrieving a non-existent game returns 404."""
        response = client.get("/api/replay/games/nonexistent-game-id")
        assert response.status_code == 404

        data = response.json()
        assert "detail" in data
        assert "not found" in data["detail"].lower()

    def test_get_game_with_metadata(self, client, populated_db):
        """Test that game metadata is properly decoded."""
        response = client.get("/api/replay/games/game-hex8-2p-1")
        assert response.status_code == 200

        data = response.json()
        assert "metadata" in data
        assert isinstance(data["metadata"], dict)
        assert data["metadata"]["source"] == "test"


class TestGetMoves:
    """Tests for GET /api/replay/games/{game_id}/moves endpoint."""

    def test_get_all_moves(self, client, populated_db):
        """Test retrieving all moves for a game."""
        response = client.get("/api/replay/games/game-hex8-2p-1/moves")
        assert response.status_code == 200

        data = response.json()
        assert "moves" in data
        assert "hasMore" in data
        assert len(data["moves"]) == 5
        assert data["hasMore"] is False

    def test_get_moves_with_range(self, client, populated_db):
        """Test retrieving moves in a specific range."""
        response = client.get("/api/replay/games/game-square8-2p-1/moves?start=0&end=3")
        assert response.status_code == 200

        data = response.json()
        assert len(data["moves"]) == 3

    def test_get_moves_with_limit(self, client, populated_db):
        """Test limiting the number of moves returned."""
        response = client.get("/api/replay/games/game-square8-2p-1/moves?limit=2")
        assert response.status_code == 200

        data = response.json()
        assert len(data["moves"]) == 2
        assert data["hasMore"] is True

    def test_pages_with_explicit_end_cover_the_game_once(self, client, populated_db):
        url = "/api/replay/games/game-hex8-2p-1/moves"
        for start, expected, more in [(0, [0, 1], True), (2, [2, 3], True), (4, [4], False), (5, [], False)]:
            page = client.get(url, params={"start": start, "end": 8, "limit": 2})
            assert page.status_code == 200
            assert [m["moveNumber"] for m in page.json()["moves"]] == expected
            assert page.json()["hasMore"] is more

    @pytest.mark.parametrize("missing", [2, 3, 4])
    def test_missing_move_rejects_only_the_damaged_page(self, client, populated_db, missing):
        game_id = "game-hex8-2p-1"
        url = f"/api/replay/games/{game_id}/moves"
        with populated_db._get_conn() as conn:
            conn.execute("DELETE FROM game_moves WHERE game_id=? AND move_number=?", (game_id, missing))
            conn.commit()

        prefix = client.get(url, params={"end": 2})
        assert prefix.status_code == 200
        assert [m["moveNumber"] for m in prefix.json()["moves"]] == [0, 1]
        assert prefix.json()["hasMore"] is True
        damaged = client.get(url, params={"start": 2})
        assert damaged.status_code == 409
        assert "moves" not in damaged.json()
        assert client.get(url, params={"start": missing, "limit": 1}).status_code == 409

    def test_get_moves_structure(self, client, populated_db):
        """Test move record structure."""
        response = client.get("/api/replay/games/game-hex8-2p-1/moves")
        assert response.status_code == 200

        data = response.json()
        move = data["moves"][0]

        # Required fields
        assert "moveNumber" in move
        assert "turnNumber" in move
        assert "player" in move
        assert "phase" in move
        assert "moveType" in move
        assert "move" in move

        # Optional v2 fields are present in MoveRecord schema (None when unset)
        assert "engineEval" in move
        assert move["engineEval"] is None or isinstance(move["engineEval"], (int, float))

    def test_get_moves_nonexistent_game(self, client, populated_db):
        """Test getting moves for non-existent game returns 404."""
        response = client.get("/api/replay/games/nonexistent-game/moves")
        assert response.status_code == 404

    def test_get_moves_invalid_limit(self, client, populated_db):
        """Test invalid limit parameter."""
        response = client.get("/api/replay/games/game-hex8-2p-1/moves?limit=2000")
        assert response.status_code == 422


class TestGetState:
    """Tests for GET /api/replay/games/{game_id}/state endpoint."""

    def test_get_initial_state(self, client, populated_db):
        """Test getting the initial state (move_number=0)."""
        response = client.get("/api/replay/games/game-hex8-2p-1/state?move_number=0")
        assert response.status_code == 200

        data = response.json()
        assert "gameState" in data
        assert "moveNumber" in data
        assert "totalMoves" in data
        assert data["moveNumber"] == 0
        assert data["totalMoves"] == 5

    @pytest.mark.parametrize(
        "damage", ["missing", "malformed", "player", "phase", "sequence", "row_actor", "row_type", "row_phase"]
    )
    def test_damaged_prefix_is_not_returned_as_a_position(self, client, populated_db, damage):
        game_id = "game-hex8-2p-1"
        url = f"/api/replay/games/{game_id}/state"
        with populated_db._get_conn() as conn:
            row = conn.execute(
                "SELECT move_json FROM game_moves WHERE game_id=? AND move_number=1", (game_id,)
            ).fetchone()
            move = json.loads(row[0])
            params = (game_id, 1)
            if damage == "missing":
                conn.execute("DELETE FROM game_moves WHERE game_id=? AND move_number=?", params)
            elif damage.startswith("row_"):
                column, value = {
                    "row_actor": ("player", 2),
                    "row_type": ("move_type", "place_ring"),
                    "row_phase": ("phase", "ring_placement"),
                }[damage]
                conn.execute(
                    f"UPDATE game_moves SET {column}=? WHERE game_id=? AND move_number=?",
                    (value, *params),
                )
            else:
                if damage == "player":
                    move["player"] = 2
                if damage == "phase":
                    move["phase"] = "ring_placement"
                if damage == "sequence":
                    move["moveNumber"] = 1
                raw = "invalid-json" if damage == "malformed" else json.dumps(move)
                conn.execute(
                    "UPDATE game_moves SET move_json=? WHERE game_id=? AND move_number=?",
                    (raw, *params),
                )
            conn.commit()

        assert client.get(url, params={"move_number": 1}).status_code == 200
        response = client.get(url, params={"move_number": 2})
        assert response.status_code == 409, (damage, response.text[:125])
        assert "move 2" in response.json()["detail"].lower()
        assert "gameState" not in response.json()

    def test_wrong_actor_not_fixed_by_trace_replay(self, client, populated_db):
        # Agreeing columns and JSON still cannot change the player on turn.
        game_id = "game-hex8-2p-1"
        with populated_db._get_conn() as conn:
            conn.execute(
                "UPDATE game_moves SET player = 2, move_json = json_set(move_json, '$.player', 2) "
                "WHERE game_id=? AND move_number=0", (game_id,),
            )
            conn.commit()
        url = f"/api/replay/games/{game_id}/state?move_number=1"
        response = client.get(url)
        assert response.status_code == 409
        assert "move 1" in response.json()["detail"].lower()
        assert client.get(url + "&legacy=true").status_code == 200

    @pytest.mark.parametrize("damage", ["missing", "corrupt", "board", "seats"])
    def test_initial_state_must_be_stored_and_match_game(self, client, populated_db, damage):
        game_id = "game-hex8-2p-1"
        statement = {
            "missing": "DELETE FROM game_initial_state WHERE game_id=?",
            "corrupt": "UPDATE game_initial_state SET initial_state_json='{}', compressed=0 WHERE game_id=?",
            "board": "UPDATE games SET board_type='square8' WHERE game_id=?",
            "seats": "UPDATE games SET num_players=3 WHERE game_id=?",
        }[damage]
        with populated_db._get_conn() as conn:
            conn.execute(statement, (game_id,))
            conn.commit()
        for ply in (0, 1):
            response = client.get(f"/api/replay/games/{game_id}/state?move_number={ply}")
            assert response.status_code == 409
            assert "initial" in response.json()["detail"].lower()
            assert "gameState" not in response.json()

    def test_get_state_at_move(self, client, populated_db):
        """Test getting state at a specific move."""
        response = client.get("/api/replay/games/game-hex8-2p-1/state?move_number=1")
        assert response.status_code == 200

        data = response.json()
        assert data["moveNumber"] == 1
        assert isinstance(data["gameState"], dict)

    def test_get_state_game_state_structure(self, client, populated_db):
        """Test that game state has proper structure."""
        response = client.get("/api/replay/games/game-hex8-2p-1/state?move_number=0")
        assert response.status_code == 200

        data = response.json()
        game_state = data["gameState"]

        # Check required GameState fields (using camelCase for JSON)
        assert "boardType" in game_state
        assert "currentPlayer" in game_state
        assert "currentPhase" in game_state
        assert "gameStatus" in game_state
        assert "players" in game_state

    def test_get_state_nonexistent_game(self, client, populated_db):
        """Test getting state for non-existent game returns 404."""
        response = client.get("/api/replay/games/nonexistent-game/state?move_number=0")
        assert response.status_code == 404

    def test_get_state_move_exceeds_total(self, client, populated_db):
        """Test that requesting move beyond total returns 400."""
        response = client.get("/api/replay/games/game-hex8-2p-1/state?move_number=100")
        assert response.status_code == 400

        data = response.json()
        assert "detail" in data
        assert "exceeds" in data["detail"].lower()

    def test_get_state_with_legacy_flag(self, client, populated_db):
        """Test using legacy replay flag."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            response = client.get(
                "/api/replay/games/game-hex8-2p-1/state?move_number=1&legacy=true"
            )
        # Should work (legacy mode is backward compatible)
        assert response.status_code == 200

    def test_get_state_engine_eval_fields(self, client, populated_db):
        """Test that engine evaluation fields are present."""
        response = client.get("/api/replay/games/game-hex8-2p-1/state?move_number=1")
        assert response.status_code == 200

        data = response.json()
        # These fields should be present (may be None)
        assert "engineEval" in data
        assert "enginePV" in data


class TestGetChoices:
    """Tests for GET /api/replay/games/{game_id}/choices endpoint."""

    def test_get_choices_no_choices(self, client, populated_db):
        """Test getting choices when none exist."""
        response = client.get(
            "/api/replay/games/game-hex8-2p-1/choices?move_number=0"
        )
        assert response.status_code == 200

        data = response.json()
        assert "choices" in data
        assert len(data["choices"]) == 0

    def test_get_choices_nonexistent_game(self, client, populated_db):
        """Test getting choices for non-existent game returns 404."""
        response = client.get(
            "/api/replay/games/nonexistent-game/choices?move_number=0"
        )
        assert response.status_code == 404

    def test_get_choices_missing_move_number(self, client, populated_db):
        """Test that move_number is required."""
        response = client.get("/api/replay/games/game-hex8-2p-1/choices")
        assert response.status_code == 422  # Validation error


class TestGetStats:
    """Tests for GET /api/replay/stats endpoint."""

    def test_get_stats(self, client, populated_db):
        """Test retrieving database statistics."""
        response = client.get("/api/replay/stats")
        assert response.status_code == 200

        data = response.json()
        assert "totalGames" in data
        assert "gamesByBoardType" in data
        assert "gamesByStatus" in data
        assert "gamesByTermination" in data
        assert "totalMoves" in data
        assert "schemaVersion" in data

        assert data["totalGames"] == 3
        assert data["totalMoves"] > 0

    def test_get_stats_board_type_breakdown(self, client, populated_db):
        """Test that board type breakdown is correct."""
        response = client.get("/api/replay/stats")
        assert response.status_code == 200

        data = response.json()
        board_types = data["gamesByBoardType"]

        assert "hex8" in board_types
        assert "square8" in board_types
        assert board_types["hex8"] == 1
        assert board_types["square8"] == 2

    def test_get_stats_empty_database(self, client):
        """Test stats on empty database."""
        response = client.get("/api/replay/stats")
        assert response.status_code == 200

        data = response.json()
        assert data["totalGames"] == 0
        assert data["totalMoves"] == 0


def test_upload_checks_buried_rings_even_if_cap_and_height_match(sample_game_state):
    game = sample_game_state
    game.board.stacks["0,0"] = RingStack(
        position=Position(x=0, y=0),
        rings=[1, 2, 2, 1],
        stack_height=4,
        cap_height=1,
        controlling_player=1,
    )
    submitted = game.model_copy(deep=True)
    submitted.board.stacks["0,0"].rings = [2, 1, 2, 1]
    valid, reason = _validate_replay_sequence(game, [], submitted)
    assert not valid
    assert "stack" in reason
    assert _validate_replay_sequence(game, [], game.model_copy(deep=True)) == (True, None)
    submitted.board.stacks.clear()
    assert _validate_replay_sequence(game, [], submitted) == (
        False, "final stack contents differ from replay"
    )
    assert _validate_replay_sequence(submitted, [], game) == (
        False, "final stack contents differ from replay"
    )


@pytest.mark.parametrize("change", [{"move_number": 4}, {"player": 2}])
def test_upload_checks_action_number_and_actor(sample_game_state, change):
    moves, final = _build_legal_move_sequence(sample_game_state, 1)
    moves[0] = moves[0].model_copy(update=change)
    valid, reason = _validate_replay_sequence(sample_game_state, moves, final)
    assert not valid
    assert "move 1" in reason


class TestStoreGame:
    """Tests for POST /api/replay/games endpoint."""

    def test_sandbox_result_requires_replay_and_cannot_grant_itself_parity(
        self, client, sample_game_state
    ):
        moves, final = _build_legal_move_sequence(sample_game_state, move_count=500)
        assert final.game_status == GameStatus.COMPLETED
        payload = {
            "gameId": "checked-upload",
            "initialState": sample_game_state.model_dump(mode="json", by_alias=True),
            "finalState": final.model_dump(mode="json", by_alias=True),
            "moves": _moves_payload(moves),
            "metadata": {
                "source": "selfplay",
                "parity_status": "passed",
                "parity_checked_at": "2026-12-15",
                "excluded_from_training": False,
            },
        }
        for duplicate in (False, True):
            response = client.post("/api/replay/games", json=payload)
            assert response.status_code == 200, response.text
            assert response.json()["acceptedForTraining"] is False
            assert response.json()["deduplicated"] is duplicate
            assert response.json()["parityStatus"] == "pending"
        saved = client.get("/api/replay/games/checked-upload").json()
        assert saved["source"] == "sandbox"
        assert saved["metadata"]["excluded_from_training"] is True
        assert "parity_checked_at" not in saved["metadata"]

        payload["gameId"] = "wrong-winner"
        payload["finalState"]["winner"] = 2 if final.winner == 1 else 1
        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 200, response.text
        assert not response.json()["acceptedForTraining"]
        assert response.json()["parityStatus"] == "non_canonical_history"
        saved = client.get("/api/replay/games/wrong-winner").json()
        assert "winner" in saved["metadata"]["replay_validation_error"]

    @pytest.mark.parametrize("after", [0, 2, -1, 9, True])
    def test_local_opponent_has_no_service_level_or_model(
        self, client, sample_game_state, sample_completed_game_state, after
    ):
        moves, _ = _build_legal_move_sequence(sample_game_state, move_count=5)
        final = sample_completed_game_state.model_dump(mode="json", by_alias=True)
        final["players"][0].update(
            type="ai", aiDifficulty=9,
            aiProfile={"mode": "local_heuristic", "difficulty": 9, "localAfterMove": after},
        )
        final["players"][1].update(
            type="ai", aiDifficulty=7, aiProfile={"mode": "service", "difficulty": 7},
        )
        payload = {
            "gameId": "local-opponent",
            "initialState": sample_game_state.model_dump(mode="json", by_alias=True),
            "finalState": final,
            "moves": _moves_payload(moves),
            "metadata": {
                "source": "sandbox",
                "termination_reason": "ring_elimination",
                "players": [{"playerNumber": 1, "playerType": "ai", "aiDifficulty": 9}],
                "player_1_ai_type": "gumbel_mcts",
                "opponent_model_id": "stale",
                "aiDiagnostics": {"nnModelId": "stale"},
            },
        }
        response = client.post("/api/replay/games", json=payload)
        if type(after) is not int or not 0 <= after <= len(moves):
            assert response.status_code == 400, response.text
            return
        assert response.status_code == 200, response.text
        saved = client.get("/api/replay/games/local-opponent").json()
        local, remote = saved["players"]
        assert local["aiDifficulty"] is None and local["aiType"] is None
        assert local["aiMode"] == "local_heuristic" and local["requestedDifficulty"] == 9
        assert local["localAfterMove"] == after
        assert remote["aiDifficulty"] == 7 and remote["aiType"] is None
        assert remote["aiMode"] == "service" and remote["localAfterMove"] is None
        meta = saved["metadata"]
        assert "aiDifficulty" not in meta["players"][0]
        assert "aiDiagnostics" not in meta and not meta.get("opponent_model_id")
        assert meta["excluded_from_training"] is True

    def test_replay_state_tracks_substitution_across_swap(self, client, sample_game_state):
        sample_game_state.rules_options = {"swapRuleEnabled": True}
        sample_game_state.players[0].type = "ai"
        sample_game_state.players[0].ai_difficulty = 8
        sample_game_state.players[1].type = "human"
        moves, final = _build_legal_move_sequence(sample_game_state, 500, swap=True)
        swap = next(m.move_number for m in moves if m.type == MoveType.SWAP_SIDES)
        assert final.game_status == GameStatus.COMPLETED
        end = final.model_dump(mode="json", by_alias=True)
        end["players"][1]["aiProfile"] = {
            "mode": "local_heuristic", "difficulty": 8, "localAfterMove": 2,
        }
        payload = {
            "gameId": "swapped-opponent",
            "initialState": sample_game_state.model_dump(mode="json", by_alias=True),
            "finalState": end,
            "moves": _moves_payload(moves),
        }
        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 200, response.text
        assert response.json()["parityStatus"] == "pending", response.text
        assert client.post("/api/replay/games", json=payload).json()["matchedContent"]
        for index, seat in [(1, 0), (2, 0), (swap, 1), (len(moves), 1)]:
            data = client.get(f"/api/replay/games/swapped-opponent/state?move_number={index}")
            assert data.status_code == 200, data.text
            players = data.json()["gameState"]["players"]
            assert players[seat]["id"] == sample_game_state.players[0].id
            assert players[seat]["type"] == "ai"
            if index < 2:
                assert players[seat]["aiDifficulty"] == 8
                assert players[seat].get("aiProfile", {}).get("mode") != "local_heuristic"
            else:
                assert players[seat]["aiDifficulty"] is None
                assert players[seat]["aiProfile"] == end["players"][1]["aiProfile"]
            assert "aiProfile" not in players[1-seat]

    def test_replay_cannot_relabel_the_winner(self, sample_game_state):
        moves, final = _build_legal_move_sequence(sample_game_state, 5)
        final.players[0].id, final.players[1].id = final.players[1].id, final.players[0].id
        valid, reason = _validate_replay_sequence(sample_game_state, moves, final)
        assert not valid
        assert "player" in reason

    def test_store_game_success(
        self, client, sample_game_state, sample_completed_game_state
    ):
        """Test successfully storing a game."""
        moves, _ = _build_legal_move_sequence(sample_game_state, move_count=5)
        payload = {
            "gameId": "test-store-game-1",
            "initialState": sample_game_state.model_dump(mode='json', by_alias=True),
            "finalState": sample_completed_game_state.model_dump(mode='json', by_alias=True),
            "moves": _moves_payload(moves),
            "metadata": {
                "source": "sandbox",
                "custom_field": "test_value",
                "termination_reason": "ring_elimination",
            },
        }

        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert data["success"] is True
        assert data["gameId"] == "test-store-game-1"
        assert data["totalMoves"] == 5
        # Five legal actions do not lead to this fixture's declared win.
        assert data["acceptedForTraining"] is False
        assert data["parityStatus"] == "non_canonical_history"

    def test_store_game_auto_generate_id(
        self, client, sample_game_state, sample_completed_game_state
    ):
        """Test storing a game without providing game ID."""
        moves, _ = _build_legal_move_sequence(sample_game_state, move_count=5)
        payload = {
            "initialState": sample_game_state.model_dump(mode='json', by_alias=True),
            "finalState": sample_completed_game_state.model_dump(mode='json', by_alias=True),
            "moves": _moves_payload(moves),
        }

        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert data["success"] is True
        assert "gameId" in data
        assert len(data["gameId"]) > 0  # Should be a UUID

    def test_store_game_with_choices(
        self, client, sample_game_state, sample_completed_game_state
    ):
        """Test storing a game with player choices."""
        moves, _ = _build_legal_move_sequence(sample_game_state, move_count=5)
        payload = {
            "initialState": sample_game_state.model_dump(mode='json', by_alias=True),
            "finalState": sample_completed_game_state.model_dump(mode='json', by_alias=True),
            "moves": _moves_payload(moves),
            "choices": [
                {
                    "choiceType": "line_order",
                    "player": 1,
                    "options": [{"lineId": 1}, {"lineId": 2}],
                    "selected": {"lineId": 1},
                }
            ],
        }

        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 200

        data = response.json()
        assert data["success"] is True
        choices = client.get(f"/api/replay/games/{data['gameId']}/choices?move_number=0")
        assert choices.json()["choices"] == [{**payload["choices"][0], "reasoning": None}]

    @pytest.fixture
    def choice_game(self, sample_game_state, sample_completed_game_state):
        moves, _ = _build_legal_move_sequence(sample_game_state, move_count=5)
        return {
            "gameId": "choice-game",
            "initialState": sample_game_state.model_dump(mode="json", by_alias=True),
            "finalState": sample_completed_game_state.model_dump(mode="json", by_alias=True),
            "moves": _moves_payload(moves),
        }

    @pytest.mark.parametrize("keys", ["camel", "snake", "both"])
    def test_store_game_preserves_choice_keys(self, client, choice_game, keys):
        url = "/api/replay/games"
        choices = []
        expected = {}
        for number, kind in ((2, "line_order"), (2, "line_reward"), (3, "line_order")):
            option = {"id": len(choices)}
            value = {"player": 1, "options": [option], "selected": option, "reasoning": f"step {number}"}
            expected.setdefault(number, {})[kind] = {**value, "choiceType": kind}
            if keys in ("camel", "both"):
                value.update(moveNumber=number, choiceType=kind)
            if keys in ("snake", "both"):
                value.update(move_number=number, choice_type=kind)
            choices.append(value)
        payload = {**choice_game, "choices": choices}
        assert client.post(url, json=payload).status_code == 200
        for number in (0, 2, 3):
            response = client.get(f"{url}/choice-game/choices?move_number={number}")
            assert response.status_code == 200
            records = response.json()["choices"]
            assert len(records) == len(expected.get(number, {}))
            assert {c["choiceType"]: c for c in records} == expected.get(number, {})
        retry = client.post(url, json=payload).json()
        assert retry["deduplicated"] and retry["matchedContent"]
        choices[0]["selected"] = {"id": 99}
        assert client.post(url, json=payload).status_code == 409

    @pytest.mark.parametrize(
        "keys",
        [[{"moveNumber": n}] for n in (True, "3", 3.0, None, -1, 2**63)]
        + [[{"choiceType": name}] for name in ("", "  ", None, 2)]
        + [
            [{"move_number": 1, "moveNumber": True}],
            [{"move_number": 1.0, "moveNumber": 1}],
            [{"move_number": 2, "moveNumber": 1}],
            [{"choice_type": "private", "choiceType": "other"}],
            [{"choice_type": []}],
            [{"choiceType": "line_order", "moveNumber": 1}, {"choice_type": "line_order", "move_number": 1}],
            [{}, {"move_number": 0, "choiceType": "unknown"}],
            [{}, {}],
        ],
    )
    def test_invalid_choice_keys_do_not_consume_game_id(self, client, choice_game, keys):
        from app.routes.replay import get_replay_db

        url = "/api/replay/games"
        choices = [{"player": n, **item} for n, item in enumerate(keys, 1)]
        response = client.post(url, json={**choice_game, "choices": choices})
        assert response.status_code == 400
        assert f"choices[{len(keys) - 1}]" in response.json()["detail"]
        assert "private" not in response.text
        assert get_replay_db().get_game_metadata("choice-game") is None
        assert client.post(url, json={**choice_game, "choices": [{"player": 1}]}).status_code == 200
        stored = client.get(f"{url}/choice-game/choices?move_number=0").json()["choices"]
        assert [c["choiceType"] for c in stored] == ["unknown"]

    @pytest.mark.parametrize(
        "invalid",
        [
            *({"player": value} for value in ("1", "private", True, 1.0, 1.5, None, [], 2**63, -(2**63) - 1)),
            *({"options": value} for value in (None, {}, "private", [1], [None])),
            *({"selected": value} for value in (None, [], "private")),
            *({"reasoning": value} for value in (5, True, {}, [])),
            *({"options": [{"id": value}]} for value in (float("nan"), float("inf"), "\ud800")),
            *({"selected": {"id": value}} for value in (float("nan"), float("-inf"), "\ud800")),
            {"selected": {"\ud800": 1}},
            {"reasoning": "\ud800"},
            {"choiceType": "\ud800"},
        ],
    )
    def test_invalid_choice_content_leaves_id_available(self, test_app, choice_game, invalid):
        from app.routes.replay import get_replay_db

        client = TestClient(test_app, raise_server_exceptions=False)
        url = "/api/replay/games"
        payload = {**choice_game, "choices": [{"moveNumber": 1}, {"choiceType": "private", **invalid}]}
        # Exercise the HTTP decoder with non-finite values and escaped lone surrogates too.
        response = client.post(url, content=json.dumps(payload), headers={"Content-Type": "application/json"})
        assert response.status_code == 400
        assert response.json()["detail"] == "choices[1]: invalid choice content"
        assert get_replay_db().get_game_metadata("choice-game") is None
        assert client.post(url, json={**choice_game, "choices": [{}]}).status_code == 200

    def test_choice_defaults_and_nested_content_round_trip(self, client, choice_game):
        url = "/api/replay/games"
        nested = {"λ": [True, 1, 1.0, None, {"name": "金"}]}
        decisions = [
            {},
            {"moveNumber": 1, "player": 0, "reasoning": None},
            {"moveNumber": 2, "choiceType": "order", "options": [nested], "selected": nested, "reasoning": ""},
        ]
        payload = {**choice_game, "choices": decisions}
        assert client.post(url, json=payload).status_code == 200
        defaults = {"choiceType": "unknown", "player": 0, "options": [], "selected": {}, "reasoning": None}
        for index, choice in enumerate(decisions):
            stored = client.get(f"{url}/choice-game/choices?move_number={index}")
            expected = {**defaults, **choice}
            expected.pop("moveNumber", None)
            assert json.dumps(stored.json()["choices"], sort_keys=True) == json.dumps([expected], sort_keys=True)
        retry = client.post(url, json=payload)
        assert retry.status_code == 200
        assert retry.json()["deduplicated"] and retry.json()["matchedContent"]

    @pytest.mark.parametrize("selected", [{"id": "\ud800"}, {"\ud800": 1}])
    def test_unreadable_legacy_choice_never_confirms_an_upload(self, client, choice_game, monkeypatch, selected):
        from app.routes import replay

        url = "/api/replay/games"
        body = json.dumps({**choice_game, "choices": [{"selected": selected}]})
        headers = {"Content-Type": "application/json"}
        # The old writer could escape broken Unicode into SQLite, then confirm
        # the retry even though the choice couldn't round-trip through GET.
        with monkeypatch.context() as patch:
            patch.setattr(replay, "_choices_for_storage", lambda choices: choices)
            assert client.post(url, content=body, headers=headers).status_code == 200
        response = client.post(url, content=body, headers=headers)
        assert response.status_code == 409
        assert "Keep the local copy" in response.json()["detail"]

    @pytest.mark.parametrize("count", [0, 1, 1000])
    def test_choice_retry_uses_one_bounded_query(self, client, choice_game, count, monkeypatch):
        from contextlib import contextmanager

        from app.routes.replay import get_replay_db

        url = "/api/replay/games"
        payload = {**choice_game, "choices": [{"moveNumber": n, "player": 1} for n in range(count)]}
        assert client.post(url, json=payload).status_code == 200
        db = get_replay_db()
        original = db._get_conn
        reads = []

        @contextmanager
        def traced():
            with original() as connection:
                connection.set_trace_callback(reads.append)
                yield connection

        monkeypatch.setattr(db, "_get_conn", traced)
        retry = client.post(url, json=payload)
        assert retry.status_code == 200
        assert retry.json()["matchedContent"]
        queries = [sql for sql in reads if "FROM GAME_CHOICES" in sql.upper()]
        assert len(queries) == 1
        assert queries[0].strip().upper().endswith(f"LIMIT {count + 1}")

    def test_choice_read_error_never_confirms_an_upload(self, client, choice_game):
        from app.routes.replay import get_replay_db

        url = "/api/replay/games"
        assert client.post(url, json=choice_game).status_code == 200
        with get_replay_db()._get_conn() as conn:
            conn.execute("ALTER TABLE game_choices RENAME TO missing_choices")
        response = client.post(url, json=choice_game)
        assert response.status_code == 500
        assert set(response.json()) == {"detail"}

    def test_legacy_ambiguous_choice_keys_cannot_confirm_content(self, client, choice_game, monkeypatch):
        from app.routes import replay

        payload = {**choice_game, "choices": [{"player": 1}, {"player": 2}]}
        url = "/api/replay/games"
        # Older writers accepted collisions and silently overwrote the first row.
        with monkeypatch.context() as patch:
            patch.setattr(replay, "_choices_for_storage", lambda choices: choices)
            assert client.post(url, json=payload).status_code == 200
        response = client.post(url, json=payload)
        assert response.status_code == 409
        assert "Keep the local copy" in response.json()["detail"]

    def test_store_game_invalid_state(self, client):
        """Test storing a game with invalid state returns 422, not 500."""
        payload = {
            "initialState": {"invalid": "state"},
            "finalState": {"invalid": "state"},
            "moves": [],
        }

        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 422
        assert "initialState" in response.json()["detail"]

    def test_store_game_invalid_final_state_returns_422(self, client, sample_game_state):
        """Malformed finalState must return 422 instead of 500."""
        payload = {
            "initialState": sample_game_state.model_dump(mode="json", by_alias=True),
            "finalState": {"invalid": "final"},
            "moves": [],
        }

        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 422
        assert "finalState" in response.json()["detail"]

    def test_store_game_invalid_move_returns_422(
        self, client, sample_game_state, sample_completed_game_state
    ):
        """Malformed move entries must return 422 instead of 500."""
        payload = {
            "initialState": sample_game_state.model_dump(mode="json", by_alias=True),
            "finalState": sample_completed_game_state.model_dump(mode="json", by_alias=True),
            "moves": [{"type": "not_a_real_move_type"}],
        }

        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 422
        assert "moves[0]" in response.json()["detail"]

    def test_store_game_missing_required_fields(self, client, sample_game_state):
        """Test storing a game without required fields."""
        payload = {
            "initialState": sample_game_state.model_dump(mode='json', by_alias=True),
            # Missing finalState and moves
        }

        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 422

    def test_store_game_too_many_moves(
        self, client, sample_game_state, sample_completed_game_state
    ):
        """Test that moves limit is enforced."""
        # Create a payload with too many moves (max is 10000)
        moves = [
            {
                "id": f"m{i}",
                "type": "place_ring",
                "player": 1,
                "to": {"x": 0, "y": 0},
            }
            for i in range(10001)
        ]

        payload = {
            "initialState": sample_game_state.model_dump(mode='json', by_alias=True),
            "finalState": sample_completed_game_state.model_dump(mode='json', by_alias=True),
            "moves": moves,
        }

        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 422  # Validation error

    def test_store_game_sets_default_source(
        self, client, sample_game_state
    ):
        """Test that source defaults to 'sandbox' when not provided."""
        moves, final = _build_legal_move_sequence(sample_game_state, move_count=500)
        payload = {
            "gameId": "test-default-source",
            "initialState": sample_game_state.model_dump(mode='json', by_alias=True),
            "finalState": final.model_dump(mode='json', by_alias=True),
            "moves": _moves_payload(moves),
        }

        response = client.post("/api/replay/games", json=payload)
        assert response.status_code == 200

        # Verify the game was stored with source='sandbox'
        get_response = client.get("/api/replay/games/test-default-source")
        assert get_response.status_code == 200

        game_data = get_response.json()
        assert game_data["metadata"]["source"] == "sandbox"

    def test_store_game_is_idempotent_by_game_id(
        self, client, sample_game_state, sample_completed_game_state
    ):
        """Duplicate game IDs are accepted as idempotent submissions."""
        moves, _ = _build_legal_move_sequence(sample_game_state, move_count=5)
        payload = {
            "gameId": "test-idempotent-store",
            "initialState": sample_game_state.model_dump(mode='json', by_alias=True),
            "finalState": sample_completed_game_state.model_dump(mode='json', by_alias=True),
            "moves": _moves_payload(moves),
            "metadata": {"source": "sandbox", "termination_reason": "ring_elimination"},
        }

        first = client.post("/api/replay/games", json=payload)
        second = client.post("/api/replay/games", json=payload)

        assert first.status_code == 200
        assert second.status_code == 200
        second_data = second.json()
        assert second_data["success"] is True
        assert second_data["deduplicated"] is True
        assert second_data["gameId"] == "test-idempotent-store"

    def test_reused_id_does_not_acknowledge_a_different_recording(
        self, client, sample_game_state, sample_completed_game_state, monkeypatch
    ):
        from app.routes.replay import get_replay_db

        moves, _ = _build_legal_move_sequence(sample_game_state, move_count=5)
        payload = {
            "gameId": "sandbox-local",
            "initialState": sample_game_state.model_dump(mode="json", by_alias=True),
            "finalState": sample_completed_game_state.model_dump(mode="json", by_alias=True),
            "moves": _moves_payload(moves),
        }
        url = "/api/replay/games"
        assert client.post(url, json=payload).status_code == 200
        other = dict(payload, moves=list(reversed(payload["moves"])))
        assert client.post(url, json=other).status_code == 409
        for field in ("initialState", "finalState"):
            changed = {**payload, field: {**payload[field], "rngSeed": 772342}}
            assert client.post(url, json=changed).status_code == 409
        assert client.post(url, json={**payload, "choices": [{"choiceId": "different"}]}).status_code == 409

        # A background sync and an explicit review may differ in transport metadata.
        retry = {**payload, "metadata": {"submissionIntent": "replay_review"}}
        duplicate = client.post(url, json=retry).json()
        assert duplicate["deduplicated"] and duplicate["matchedContent"]
        db = get_replay_db()
        lookup = db.get_game_metadata
        for request, expected in ((other, 409), (retry, 200)):
            # Emulate both uploads passing their first lookup before the insert.
            with monkeypatch.context() as patch:
                checks = iter([None, lookup("sandbox-local")])
                patch.setattr(db, "get_game_metadata", lambda game_id: next(checks))
                assert client.post(url, json=request).status_code == expected
        assert client.post(url, json=payload).json()["matchedContent"] is True

    def test_older_record_without_a_content_receipt_does_not_acknowledge_an_upload(
        self, client, populated_db
    ):
        game_id = client.get("/api/replay/games").json()["games"][0]["gameId"]
        response = client.post(
            "/api/replay/games",
            json={"gameId": game_id, "initialState": {}, "finalState": {}, "moves": []},
        )
        assert response.status_code == 409

    def test_non_replayable_human_sandbox_game_is_quarantined(
        self, client, sample_game_state, sample_completed_game_state
    ):
        """Human/sandbox games are recorded but excluded if Python replay rejects them."""
        legal_first_move = GameEngine.get_valid_moves(
            sample_game_state,
            sample_game_state.current_player,
        )[0].model_copy(
            update={
                "id": "m1",
                "move_number": 1,
                "timestamp": datetime.now(),
            }
        )
        invalid_skip = Move(
            id="bad-skip",
            type=MoveType.SKIP_PLACEMENT,
            player=sample_game_state.current_player,
            to=Position(x=0, y=0),
            timestamp=datetime.now(),
        )
        moves = [
            legal_first_move,
            *[
                invalid_skip.model_copy(update={"id": f"bad-skip-{idx}", "move_number": idx})
                for idx in range(2, 6)
            ],
        ]
        payload = {
            "gameId": "test-quarantined-human-sandbox",
            "initialState": sample_game_state.model_dump(mode='json', by_alias=True),
            "finalState": sample_completed_game_state.model_dump(mode='json', by_alias=True),
            "moves": _moves_payload(moves),
            "metadata": {
                "source": "sandbox",
                "playerTypes": ["human", "ai"],
                "termination_reason": "ring_elimination",
            },
        }

        response = client.post("/api/replay/games", json=payload)

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["acceptedForTraining"] is False
        assert data["parityStatus"] == "non_canonical_history"

        get_response = client.get("/api/replay/games/test-quarantined-human-sandbox")
        assert get_response.status_code == 200
        game_data = get_response.json()
        assert game_data["source"] == "human_vs_ai_quarantine"
        assert game_data["metadata"]["excluded_from_training"] is True
        assert "replay_validation_error" in game_data["metadata"]


class TestReplayUploadRetry:
    """An upload receipt lets the client discard its offline copy."""

    @pytest.fixture(scope="class", params=["pending", "non_canonical_history"])
    def recording(self, request):
        initial = create_initial_state(board_type=BoardType.SQUARE8, num_players=2)
        moves, final = _build_legal_move_sequence(initial, move_count=500)
        assert final.game_status == GameStatus.COMPLETED
        if request.param == "non_canonical_history":
            # Invalid consecutive skips must remain retrievable for review.
            moves = [
                moves[0],
                *[Move(id=f"bad-skip-{n}", type=MoveType.SKIP_PLACEMENT, player=1, moveNumber=n) for n in range(2, 6)],
            ]
        actions = _moves_payload(moves)
        actions[0].pop("timestamp", None)
        actions[0].pop("phase", None)
        return request.param, {
            "gameId": "retry",
            "initialState": initial.model_dump(mode="json", by_alias=True),
            "moves": actions,
            "finalState": final.model_dump(mode="json", by_alias=True),
        }

    @pytest.mark.parametrize("case", ["intact", "lost-profile", "wrong-level", "wrong-switch", "boolean-switch"])
    def test_retry_checks_opponent_profile(self, client, recording, case):
        import copy

        from app.routes.replay import get_replay_db

        _, original = recording
        payload = copy.deepcopy(original)
        payload["finalState"]["players"][0].update(
            type="ai", aiDifficulty=9,
            aiProfile={"mode": "local_heuristic", "difficulty": 9, "localAfterMove": 1},
        )
        url = "/api/replay/games"
        first = client.post(url, json=payload)
        assert first.status_code == 200
        db = get_replay_db()
        saved = client.get(url + "/retry").json()
        assert saved["players"][0]["requestedDifficulty"] == 9
        assert saved["players"][0]["localAfterMove"] == 1
        meta = saved["metadata"]
        if case != "intact":
            if case == "lost-profile":
                del meta["players"][0]
            elif case == "wrong-level":
                meta["players"][0]["requestedDifficulty"] = 4
            else:
                meta["players"][0]["localAfterMove"] = True if case == "boolean-switch" else 2
            with db._get_conn() as conn:
                conn.execute("UPDATE games SET metadata_json=? WHERE game_id='retry'", (json.dumps(meta),))
                conn.commit()
            changed = client.get(url + "/retry").json()
            assert changed["players"][0] != saved["players"][0]
        self._check_retries(client, db, payload, first.json()["parityStatus"], intact=case == "intact")

    @pytest.mark.parametrize("case", ["duplicate", "winner", "board"])
    def test_invalid_upload_keeps_id_available(self, client, recording, case):
        import copy

        _, payload = recording
        bad = copy.deepcopy(payload)
        if case == "duplicate":
            bad["finalState"]["players"][1]["playerNumber"] = 1
        elif case == "winner":
            bad["finalState"]["winner"] = 3
        else:
            bad["initialState"]["board"]["type"] = "hex8"
        url = "/api/replay/games"
        assert client.post(url, json=bad).status_code == 400
        assert client.post(url, json=payload).status_code == 200

    def test_omitted_phase_requires_the_tracked_pre_action_phase(self, client, recording):
        from app.routes.replay import get_replay_db

        parity, payload = recording
        assert "phase" not in payload["moves"][0]
        assert client.post("/api/replay/games", json=payload).status_code == 200
        db = get_replay_db()
        with db._get_conn() as conn:
            changed = conn.execute(
                "UPDATE game_history_entries SET phase_before='movement' WHERE game_id='retry' AND move_number=0"
            )
            assert changed.rowcount == (1 if parity == "pending" else 0)
            conn.commit()
        self._check_retries(client, db, payload, parity, intact=parity == "non_canonical_history")

    @pytest.mark.parametrize(
        "damage",
        [
            "intact", "missing-seat", "shifted-seat", "no-seats", "wrong-type",
            "wrong-score", "wrong-board", "wrong-count", "wrong-turns", "bad-ai-level",
        ],
    )
    def test_retry_requires_readable_game_details(self, client, recording, damage):
        from app.routes.replay import get_replay_db

        parity, payload = recording
        url = "/api/replay/games"
        assert client.post(url, json=payload).status_code == 200
        db = get_replay_db()
        if damage != "intact":
            sql = {
                "missing-seat": "DELETE FROM game_players WHERE player_number=2",
                "shifted-seat": "UPDATE game_players SET player_number=3 WHERE player_number=2",
                "no-seats": "DELETE FROM game_players WHERE 1",
                "wrong-type": "UPDATE game_players SET player_type='other' WHERE player_number=1",
                "wrong-score": "UPDATE game_players SET final_territory_spaces=999 WHERE player_number=1",
                "wrong-board": "UPDATE games SET board_type='hex8' WHERE 1",
                "wrong-count": "UPDATE games SET num_players=3 WHERE 1",
                "wrong-turns": "UPDATE games SET total_turns=999 WHERE 1",
                "bad-ai-level": "UPDATE game_players SET ai_difficulty='bad' WHERE player_number=1",
            }[damage]
            with db._get_conn() as conn:
                assert conn.execute(sql + " AND game_id='retry'").rowcount > 0
                conn.commit()
        if damage in ("missing-seat", "shifted-seat", "wrong-count"):
            assert client.get(url + "/retry").status_code == 409
        if damage in ("intact", "no-seats"):
            # Legacy detail reads can omit the roster. New upload receipts cannot.
            assert client.get(url + "/retry").status_code == 200
        if damage == "wrong-board":
            assert client.get(url + "/retry/state").status_code == 409
        self._check_retries(client, db, payload, parity, intact=damage == "intact")

    @pytest.mark.parametrize(
        "damage",
        [
            "none",
            "all",
            "first",
            "middle",
            "last",
            "extra",
            "negative-key",
            "gap",
            "malformed",
            "array",
            "changed",
            "boolean",
            "player",
            "type",
            "phase",
            "empty-phase",
            "turn-text",
            "turn-wrong",
            "think-text",
            "think-wrong",
            "timestamp-wrong",
            "engine-pv-type",
        ],
    )
    def test_retry_requires_intact_recorded_actions(self, client, recording, damage):
        from app.routes.replay import get_replay_db

        parity, payload = recording
        url = "/api/replay/games"
        first = client.post(url, json=payload)
        assert first.status_code == 200, first.text
        assert first.json()["parityStatus"] == parity
        db = get_replay_db()
        count = len(payload["moves"])
        with db._get_conn() as conn:
            if damage != "none":
                if damage == "all":
                    result = conn.execute("DELETE FROM game_moves WHERE game_id='retry'")
                elif damage in ("first", "middle", "last"):
                    index = {"first": 0, "middle": count // 2, "last": count - 1}[damage]
                    result = conn.execute("DELETE FROM game_moves WHERE game_id='retry' AND move_number=?", (index,))
                elif damage in ("extra", "negative-key"):
                    result = conn.execute(
                        "INSERT INTO game_moves (game_id, move_number, turn_number, player, phase, move_type, move_json) "
                        "SELECT game_id, ?, turn_number, player, phase, move_type, move_json FROM game_moves "
                        "WHERE game_id='retry' AND move_number=0",
                        (count if damage == "extra" else -1,),
                    )
                elif damage == "gap":
                    result = conn.execute(
                        "UPDATE game_moves SET move_number=? WHERE game_id='retry' AND move_number=?",
                        (count, count - 1),
                    )
                else:
                    change = {
                        "malformed": "move_json='{'",
                        "array": "move_json='[]'",
                        "changed": "move_json=json_set(move_json, '$.id', 'substituted')",
                        "boolean": "move_json=json_set(move_json, '$.player', json('true'))",
                        "player": "player=2",
                        "type": "move_type='skip_placement'",
                        "phase": "phase='game_over'",
                        "turn-text": "turn_number='bad'",
                        "turn-wrong": "turn_number=999",
                        "think-text": "think_time_ms='bad'",
                        "think-wrong": "think_time_ms=123456",
                        "timestamp-wrong": "timestamp='2001-01-01T00:00:00'",
                        "engine-pv-type": "engine_pv='{}'",
                        "empty-phase": "phase=''",
                    }[damage]
                    result = conn.execute(f"UPDATE game_moves SET {change} WHERE game_id='retry' AND move_number=0")
                assert result.rowcount > 0
                conn.commit()
        self._check_retries(client, db, payload, parity, intact=damage == "none")

    @pytest.mark.parametrize(
        "case",
        [
            "pristine",
            "history-on-upload",
            "missing-default",
            "boolean-seat",
            "invalid-flag",
            "null-flag",
            "reordered-initial",
            "compressed",
            "deleted",
            "seed",
            "player",
            "history-in-storage",
            "malformed",
            "array",
            "bad-gzip",
            "truncated-gzip",
            "text-as-gzip",
        ],
    )
    def test_retry_requires_intact_initial_state(self, client, recording, case):
        import gzip

        from app.routes.replay import get_replay_db

        parity, original = recording
        initial = {**original["initialState"], "rngSeed": 0}
        if case == "history-on-upload":
            initial["moveHistory"] = original["moves"][:1]
        payload = {**original, "initialState": initial}
        first = client.post("/api/replay/games", json=payload)
        assert first.status_code == 200, first.text
        assert first.json()["parityStatus"] == parity
        db = get_replay_db()
        with db._get_conn() as conn:
            raw = conn.execute("SELECT initial_state_json FROM game_initial_state WHERE game_id='retry'").fetchone()[0]
            state = json.loads(raw)
            assert not state["moveHistory"]
            if case == "deleted":
                conn.execute("DELETE FROM game_initial_state WHERE game_id='retry'")
            elif case not in ("pristine", "history-on-upload"):
                compressed = case in ("compressed", "bad-gzip", "truncated-gzip", "text-as-gzip")
                if case == "seed":
                    state["rngSeed"] = 17
                elif case == "player":
                    state["players"][0]["id"] = "replacement"
                elif case == "history-in-storage":
                    state["moveHistory"] = payload["moves"][:1]
                elif case == "missing-default":
                    del state["spectators"]
                elif case == "boolean-seat":
                    state["players"][0]["playerNumber"] = True
                elif case == "invalid-flag":
                    compressed = 2
                elif case == "null-flag":
                    compressed = None
                replacement = {
                    "reordered-initial": json.dumps(dict(reversed(state.items()))),
                    "invalid-flag": gzip.compress(raw.encode()),
                    "compressed": gzip.compress(raw.encode()),
                    "bad-gzip": b"invalid",
                    "truncated-gzip": gzip.compress(raw.encode())[:-4],
                    "text-as-gzip": raw,
                    "malformed": "{",
                    "array": "[]",
                }.get(case, json.dumps(state))
                conn.execute(
                    "UPDATE game_initial_state SET initial_state_json=?, compressed=? WHERE game_id='retry'",
                    (replacement, compressed),
                )
            conn.commit()
        intact = case in ("pristine", "history-on-upload", "compressed", "reordered-initial")
        self._check_retries(client, db, payload, parity, intact=intact)

    @pytest.mark.parametrize(
        "case",
        [
            "pristine",
            "lost-winner",
            "other-seat",
            "extra-seat",
            "text-winner",
            "active",
            "abandoned",
            "in_progress",
            "",
            "unknown",
            "intact-draw",
            "invented-winner",
        ],
    )
    def test_retry_requires_intact_result(self, client, recording, case):
        from app.routes.replay import get_replay_db

        parity, payload = recording
        winner = payload["finalState"]["winner"]
        assert winner in (1, 2)
        status = payload["finalState"]["gameStatus"]
        if case in ("intact-draw", "invented-winner"):
            # Stalemate permits no winner. The synthetic actions do not lead
            # to that result, so the game is archived for review.
            payload = {
                **payload,
                "finalState": {**payload["finalState"], "winner": None},
                "metadata": {"termination_reason": "stalemate"},
            }
            winner = None
            parity = "non_canonical_history"

        first = client.post("/api/replay/games", json=payload)
        assert first.status_code == 200, first.text
        assert first.json()["parityStatus"] == parity
        db = get_replay_db()
        intact = case in ("pristine", "intact-draw")
        if not intact:
            if case == "invented-winner":
                winner = 1
            elif case == "lost-winner":
                winner = None
            elif case == "other-seat":
                winner = 3 - winner
            elif case == "extra-seat":
                winner = 3
            elif case == "text-winner":
                winner = "unknown"
            else:
                status = case
            with db._get_conn() as conn:
                changed = conn.execute(
                    "UPDATE games SET winner=?, game_status=? WHERE game_id='retry'", (winner, status)
                )
                assert changed.rowcount == 1
                conn.commit()
        self._check_retries(client, db, payload, parity, intact=intact)

    @pytest.mark.parametrize(
        "case",
        [
            "pristine",
            "defaults",
            "empty",
            "legacy-single",
            "legacy-collapsed",
            "missing",
            "extra",
            "stray",
            "number",
            "type",
            "player",
            "options",
            "selection",
            "reasoning",
            "invalid-options",
            "invalid-selection",
            "boolean",
            "float",
        ],
    )
    def test_retry_requires_intact_choices(self, client, recording, case):
        from app.routes.replay import get_replay_db

        parity, original = recording
        choices = [
            {"moveNumber": 3, "choiceType": "order", "player": 1},
            {"moveNumber": 2, "choiceType": "order", "player": 2},
            {
                "moveNumber": 2,
                "choiceType": "reward",
                "player": 1,
                "reasoning": "fixture",
                "options": [{"id": 1}, {"id": 2}],
                "selected": {"id": 1, "label": "one"},
            },
        ]
        if case in ("empty", "stray"):
            choices = []
        elif case == "legacy-single":
            choices = choices[-1:]
        elif case == "defaults":
            choices = [{}]
        payload = {**original, "choices": choices}
        first = client.post("/api/replay/games", json=payload)
        assert first.status_code == 200, first.text
        assert first.json()["parityStatus"] == parity
        db = get_replay_db()
        with db._get_conn() as conn:
            if case in ("legacy-single", "legacy-collapsed"):
                # Pre-normalization storage lost camelCase keys. Only the last value survived.
                conn.execute("DELETE FROM game_choices WHERE choice_type='order'")
                conn.execute("UPDATE game_choices SET move_number=0, choice_type='unknown'")
            elif case == "missing":
                conn.execute("DELETE FROM game_choices WHERE move_number=3")
            elif case in ("extra", "stray"):
                conn.execute("INSERT INTO game_choices VALUES ('retry', 5, 'extra', 1, '[]', '{}', NULL)")
            elif case not in ("defaults", "empty"):
                change = {
                    "pristine": """selected_option_json='{"label":"one","id":1}'""",
                    "number": "move_number=1",
                    "type": "choice_type='other'",
                    "player": "player=2",
                    "options": "options_json='[]'",
                    "selection": "selected_option_json='{}'",
                    "reasoning": "ai_reasoning=NULL",
                    "invalid-options": "options_json='{'",
                    "invalid-selection": "selected_option_json='['",
                    "boolean": """selected_option_json='{"id":true,"label":"one"}'""",
                    "float": """selected_option_json='{"id":1.0,"label":"one"}'""",
                }[case]
                result = conn.execute(f"UPDATE game_choices SET {change} WHERE choice_type='reward'")
                assert result.rowcount == 1
            conn.commit()
        self._check_retries(client, db, payload, parity, intact=case in ("pristine", "defaults", "empty"))

    def test_recorded_final_board_uses_slot_zero_for_empty_history(self, client, sample_game_state):
        from app.db.replay_snapshot_queries import read_recorded_final_state
        from app.routes.replay import get_replay_db

        # Exercise the writer's zero-move convention on a synthetic legacy row.
        # The upload endpoint still enforces its usual minimum game length.
        game_id = "empty-history"
        db = get_replay_db()
        with db._get_conn() as conn:
            db._create_game_placeholder_conn(conn, game_id, sample_game_state, {})
            db._store_snapshot_conn(conn, game_id, 0, sample_game_state)
            conn.commit()
        assert read_recorded_final_state(db, game_id, 0) == sample_game_state.model_dump_json(by_alias=True)
        assert read_recorded_final_state(db, game_id, 2) is None

    @pytest.mark.parametrize(
        "case",
        [
            "intact",
            "reordered",
            "compressed",
            "no-hash",
            "deleted",
            "wrong-index",
            "malformed",
            "array",
            "bad-gzip",
            "truncated-gzip",
            "text-as-gzip",
            "seed",
            "player",
            "board",
            "history",
            "missing-field",
            "invalid-compression",
        ],
    )
    def test_retry_requires_recorded_final_board(self, client, recording, case):
        import gzip

        from app.routes.replay import get_replay_db

        parity, payload = recording
        url = "/api/replay/games"
        first = client.post(url, json=payload)
        assert first.status_code == 200, first.text
        assert first.json()["parityStatus"] == parity
        db = get_replay_db()
        last = len(payload["moves"]) - 1
        key = "WHERE game_id='retry' AND move_number=?"
        with db._get_conn() as conn:
            raw = conn.execute(f"SELECT state_json FROM game_state_snapshots {key}", (last,)).fetchone()[0]
            state = json.loads(raw)
            if case == "deleted":
                change = conn.execute(f"DELETE FROM game_state_snapshots {key}", (last,))
            elif case == "wrong-index":
                change = conn.execute(f"UPDATE game_state_snapshots SET move_number=? {key}", (last + 1, last))
            elif case == "no-hash":
                change = conn.execute(f"UPDATE game_state_snapshots SET state_hash=NULL {key}", (last,))
            elif case == "intact":
                # An intermediate cache entry cannot stand in for the final
                # board, nor should losing it invalidate the actual upload.
                if parity == "pending":
                    cache = conn.execute(
                        "DELETE FROM game_state_snapshots WHERE game_id='retry' AND move_number < ?", (last,)
                    )
                    assert cache.rowcount > 0
                change = None
            else:
                if case == "seed":
                    state["rngSeed"] = 17
                elif case == "player":
                    state["players"][0]["id"] = "replacement"
                elif case == "board":
                    state["board"]["size"] += 1
                elif case == "history":
                    history = state["moveHistory"]
                    assert history
                    state["moveHistory"] = history[:-1]
                elif case == "missing-field":
                    del state["rngSeed"]
                zipped = gzip.compress(raw.encode())
                data = {
                    "reordered": json.dumps(dict(reversed(state.items()))),
                    "compressed": zipped,
                    "bad-gzip": b"invalid",
                    "truncated-gzip": zipped[:-4],
                    "text-as-gzip": raw,
                    "malformed": "{",
                    "array": "[]",
                    "invalid-compression": raw,
                }.get(case, json.dumps(state))
                compressed = case in ("compressed", "bad-gzip", "truncated-gzip", "text-as-gzip")
                flag = 2 if case == "invalid-compression" else int(compressed)
                change = conn.execute(
                    f"UPDATE game_state_snapshots SET state_json=?, compressed=? {key}", (data, flag, last)
                )
            if change is not None:
                assert change.rowcount == 1
            conn.commit()
        self._check_retries(
            client, db, payload, parity, intact=case in ("intact", "compressed", "reordered", "no-hash")
        )

    @staticmethod
    def _check_retries(client, db, payload, parity, *, intact):
        from unittest.mock import patch

        def rows():
            with db._get_conn() as conn:
                return [
                    tuple(row)
                    for query in (
                        "SELECT * FROM games WHERE game_id='retry'",
                        "SELECT * FROM game_players WHERE game_id='retry' ORDER BY player_number",
                        "SELECT * FROM game_choices WHERE game_id='retry' ORDER BY move_number, choice_type",
                        "SELECT * FROM game_initial_state WHERE game_id='retry'",
                        "SELECT * FROM game_state_snapshots WHERE game_id='retry' ORDER BY move_number",
                        "SELECT * FROM game_moves WHERE game_id='retry' ORDER BY move_number",
                    )
                    for row in conn.execute(query)
                ]

        before = rows()
        url = "/api/replay/games"
        with (
            patch("app.routes.replay._validate_replay_sequence") as validate,
            patch.object(GameEngine, "apply_move") as apply,
        ):
            regular = client.post(url, json=payload)
            validate.assert_not_called()
            apply.assert_not_called()
        # A concurrent insert wins after the first lookup misses. Exercise the
        # real uniqueness error and the subsequent metadata lookup.
        with patch.object(db, "get_game_metadata", side_effect=[None, db.get_game_metadata("retry")]) as lookup:
            raced = client.post(url, json=payload)
            assert lookup.call_count == 2

        assert rows() == before
        assert [regular.status_code, raced.status_code] == [200 if intact else 409] * 2
        for response in (regular, raced):
            data = response.json()
            if intact:
                assert data["success"] and data["deduplicated"] and data["matchedContent"]
                assert data["parityStatus"] == parity
            else:
                assert set(data) == {"detail"}
                assert "Keep the local copy" in data["detail"]

    @pytest.mark.parametrize("explicit", [True, False])
    def test_capture_phase_cannot_change_even_to_another_allowed_phase(
        self, client, sample_game_state, sample_completed_game_state, explicit
    ):
        from app.routes.replay import get_replay_db

        moves, _ = _build_legal_move_sequence(sample_game_state, move_count=5)
        actions = _moves_payload(moves)
        actions[1].update(
            {
                "type": "overtaking_capture",
                "phase": "capture",
                "from": {"x": 0, "y": 0},
                "captureTarget": {"x": 1, "y": 0},
                "to": {"x": 2, "y": 0},
            }
        )
        if not explicit:
            actions[1].pop("phase")
        payload = {
            "gameId": "retry",
            "initialState": sample_game_state.model_dump(mode="json", by_alias=True),
            "moves": actions,
            "finalState": sample_completed_game_state.model_dump(mode="json", by_alias=True),
        }
        url = "/api/replay/games"
        first = client.post(url, json=payload)
        assert first.status_code == 200
        parity = first.json()["parityStatus"]
        assert parity == "non_canonical_history"
        db = get_replay_db()
        self._check_retries(client, db, payload, parity, intact=True)
        original, changed = ("capture", "movement") if explicit else ("movement", "capture")
        with db._get_conn() as conn:
            result = conn.execute(
                "UPDATE game_moves SET phase=? WHERE game_id='retry' AND move_number=1 AND phase=?",
                (changed, original),
            )
            assert result.rowcount == 1
            conn.commit()
        self._check_retries(client, db, payload, parity, intact=False)


class TestErrorHandling:
    """Tests for error handling and edge cases."""

    def test_missing_database(self, client):
        """Test behavior when database doesn't exist (should auto-create)."""
        # The database is created automatically, so this should work
        response = client.get("/api/replay/stats")
        assert response.status_code == 200

    def test_invalid_game_id_format(self, client, populated_db):
        """Test various invalid game ID formats."""
        # Empty string
        response = client.get("/api/replay/games/", follow_redirects=False)
        assert response.status_code in [307, 404, 405]

        # Special characters should work (URLEncoded)
        response = client.get("/api/replay/games/test%20game%20id")
        assert response.status_code == 404  # Game doesn't exist

    def test_concurrent_requests(self, client, populated_db):
        """Test that concurrent requests don't cause issues."""
        import concurrent.futures

        def make_request():
            return client.get("/api/replay/games")

        # Make 10 concurrent requests
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as executor:
            futures = [executor.submit(make_request) for _ in range(10)]
            results = [f.result() for f in concurrent.futures.as_completed(futures)]

        # All should succeed
        assert all(r.status_code == 200 for r in results)

    def test_malformed_json_in_post(self, client):
        """Test POST with malformed JSON."""
        response = client.post(
            "/api/replay/games",
            content="invalid json{{{",
            headers={"Content-Type": "application/json"},
        )
        assert response.status_code == 422


class TestPaginationEdgeCases:
    """Tests for pagination edge cases."""

    def test_offset_beyond_total(self, client, populated_db):
        """Test offset beyond total games."""
        response = client.get("/api/replay/games?offset=1000")
        assert response.status_code == 200

        data = response.json()
        assert len(data["games"]) == 0
        assert data["total"] == 3
        assert data["hasMore"] is False

    def test_limit_zero(self, client, populated_db):
        """Test limit of zero (should fail validation)."""
        response = client.get("/api/replay/games?limit=0")
        assert response.status_code == 422

    def test_exact_page_boundary(self, client, populated_db):
        """Test when limit exactly matches remaining items."""
        response = client.get("/api/replay/games?limit=3")
        assert response.status_code == 200

        data = response.json()
        assert len(data["games"]) == 3
        assert data["hasMore"] is False


class TestResponseSchema:
    """Tests to verify response schema compliance."""

    def test_game_metadata_schema(self, client, populated_db):
        """Test GameMetadata response schema."""
        response = client.get("/api/replay/games/game-hex8-2p-1")
        assert response.status_code == 200

        data = response.json()

        # Required fields
        required_fields = [
            "gameId", "boardType", "numPlayers", "totalMoves", "totalTurns", "createdAt"
        ]
        for field in required_fields:
            assert field in data, f"Missing required field: {field}"

        # Optional fields should be present (may be None)
        optional_fields = [
            "winner", "terminationReason", "completedAt", "durationMs", "source",
            "timeControlType", "initialTimeMs", "timeIncrementMs", "metadata", "players"
        ]
        for field in optional_fields:
            assert field in data, f"Missing optional field: {field}"

    def test_move_record_schema(self, client, populated_db):
        """Test MoveRecord response schema."""
        response = client.get("/api/replay/games/game-hex8-2p-1/moves")
        assert response.status_code == 200

        data = response.json()
        move = data["moves"][0]

        # Required fields
        required_fields = [
            "moveNumber", "turnNumber", "player", "phase", "moveType", "move"
        ]
        for field in required_fields:
            assert field in move, f"Missing required field: {field}"

    def test_stats_response_schema(self, client, populated_db):
        """Test StatsResponse schema."""
        response = client.get("/api/replay/stats")
        assert response.status_code == 200

        data = response.json()

        required_fields = [
            "totalGames", "gamesByBoardType", "gamesByStatus",
            "gamesByTermination", "totalMoves", "schemaVersion"
        ]
        for field in required_fields:
            assert field in data, f"Missing required field: {field}"

        # Check types
        assert isinstance(data["totalGames"], int)
        assert isinstance(data["gamesByBoardType"], dict)
        assert isinstance(data["schemaVersion"], int)
