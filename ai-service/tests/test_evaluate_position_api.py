import os
import sys
import unittest
from datetime import datetime

from fastapi.encoders import jsonable_encoder
from fastapi.testclient import TestClient

# Ensure app package is importable when running tests directly.
sys.path.append(os.path.join(os.path.dirname(__file__), "../"))

from app.main import app
from app.models import (
  BoardState,
  BoardType,
  GamePhase,
  GameState,
  GameStatus,
  Player,
  TimeControl,
)


def make_initial_state() -> GameState:
  """Construct a minimal SQUARE8 GameState for /ai/evaluate_position tests."""
  return GameState(
      id="eval-position-test-game",
      boardType=BoardType.SQUARE8,
      board=BoardState(type=BoardType.SQUARE8, size=8),
      players=[
          Player(
              id="p1",
              username="P1",
              type="human",
              playerNumber=1,
              isReady=True,
              timeRemaining=600,
              ringsInHand=20,
              eliminatedRings=0,
              territorySpaces=0,
              aiDifficulty=None,
          ),
          Player(
              id="p2",
              username="P2",
              type="human",
              playerNumber=2,
              isReady=True,
              timeRemaining=600,
              ringsInHand=20,
              eliminatedRings=0,
              territorySpaces=0,
              aiDifficulty=None,
          ),
      ],
      currentPhase=GamePhase.RING_PLACEMENT,
      currentPlayer=1,
      moveHistory=[],
      timeControl=TimeControl(initialTime=600, increment=0, type="blitz"),
      spectators=[],
      gameStatus=GameStatus.ACTIVE,
      createdAt=datetime.now(),
      lastMoveAt=datetime.now(),
      isRated=False,
      maxPlayers=2,
      totalRingsInPlay=36,
      totalRingsEliminated=0,
      victoryThreshold=18,  # RR-CANON-R061: ringsPerPlayer
      territoryVictoryThreshold=33,
      chainCaptureState=None,
      mustMoveFromStackKey=None,
      zobristHash=0,
  )


class TestEvaluatePositionAPI(unittest.TestCase):
  def setUp(self) -> None:
      self.client = TestClient(app)

  def test_evaluate_position_returns_per_player_scores(self) -> None:
      state = make_initial_state()

      payload = {
          "game_state": jsonable_encoder(state, by_alias=True),
      }

      response = self.client.post("/ai/evaluate_position", json=payload)
      self.assertEqual(
          response.status_code,
          200,
          msg=f"status={response.status_code}, body={response.text}",
      )

      body = response.json()

      # Basic top-level fields
      self.assertEqual(body["game_id"], state.id)
      self.assertEqual(body["board_type"], state.board_type.value)
      self.assertEqual(body["move_number"], 0)
      self.assertEqual(body["evaluation_scale"], "zero_sum_margin")
      self.assertIn("engine_profile", body)
      self.assertIn("generated_at", body)

      # Per-player evaluations should be present and roughly zero-sum.
      per_player = body["per_player"]
      self.assertIn("1", per_player)
      self.assertIn("2", per_player)

      total_sum = float(per_player["1"]["totalEval"]) + float(per_player["2"]["totalEval"])
      self.assertAlmostEqual(total_sum, 0.0, places=3)



def test_profile_reports_actual_heuristic_and_does_not_score_every_player_twice(monkeypatch):
    from app.ai.heuristic_ai import HeuristicAI

    calls = []

    def breakdown(ai, state):
        calls.append(ai.player_number)
        sign = 1 if ai.player_number == 1 else -1
        return {"total": 25.8 * sign, "territory": -24 * sign, "eliminated_rings": -7.5 * sign}

    def redundant(*args):
        raise AssertionError("the breakdown already included a total")

    monkeypatch.setattr(HeuristicAI, "get_evaluation_breakdown", breakdown)
    monkeypatch.setattr(HeuristicAI, "evaluate_position", redundant)
    response = TestClient(app).post("/ai/evaluate_position", json={
        "game_state": make_initial_state().model_dump(mode="json", by_alias=True),
        "engine_profile": "neural-d10",
    })
    assert response.status_code == 200
    data = response.json()
    assert data["engine_profile"] == "heuristic_v1_d5"
    assert calls == [1, 2]
    assert data["per_player"]["1"]["totalEval"] == 25.8
    assert data["per_player"]["1"]["territoryEval"] == -24
    assert data["per_player"]["1"]["ringEval"] == -7.5
