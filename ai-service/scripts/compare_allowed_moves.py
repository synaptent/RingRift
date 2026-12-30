#!/usr/bin/env python3
"""Compare the allowed moves of the Python and TypeScript rules engines, position by position.

Replays recorded games in both engines. Before every move, each engine lists the moves that it
allows, and the two lists must hold the same choices. The other parity checks compare the
positions after the played moves, so they can't see a move that only one engine allows.

The order of the lists isn't compared: the engines often list the same moves in different orders.

The files hold games as written by scripts/generate_py_differential_fixture.py. That script also
makes the games for a longer run. Recordings marked explicit-v2 use that turn protocol in
both engines. Prints a report and ends with 1 if anything differs.

Usage (from ai-service/):
  PYTHONPATH=. python scripts/compare_allowed_moves.py ../tests/fixtures/py-differential/games.json
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from app.db.replay_serialization import _compute_state_hash
from app.game_engine import GameEngine
from app.models import BoardType, GameStatus, Move
from app.training.initial_state import create_initial_state

if TYPE_CHECKING:
    from app.models import GameState

REPO = Path(__file__).resolve().parents[2]


def allowed_moves(state: GameState) -> list[Move]:
    """The choices, or the one entry to record when the phase offers no choice."""
    player = state.current_player
    moves = GameEngine.get_valid_moves(state, player)
    if moves or state.game_status != GameStatus.ACTIVE:
        return moves
    requirement = GameEngine.get_phase_requirement(state, player)
    return [GameEngine.synthesize_bookkeeping_move(requirement, state)] if requirement else []


def _line(value: dict[str, Any]) -> str:
    return json.dumps(value, separators=(",", ":")) + "\n"


class InvalidRecording(ValueError):
    """The selected fixture cannot be replayed as written."""


def _position(state: GameState) -> dict[str, Any]:
    return {
        "hash": _compute_state_hash(state),
        "allowed": [m.model_dump(mode="json", by_alias=True, exclude_none=True) for m in allowed_moves(state)],
    }


def write_game(name: str, game: dict[str, Any], out: TextIO) -> None:
    """Replay one game here and write each position's allowed moves and the played move."""
    moves = game.get("moves")
    if not isinstance(moves, list):
        raise InvalidRecording(f"{name}: expected a list of moves")
    header = {"game": name, "board": game["board"], "players": game["players"]}
    state = create_initial_state(board_type=BoardType(game["board"]), num_players=game["players"])
    if "turnProtocol" in game:
        if game["turnProtocol"] != "explicit-v2":
            raise InvalidRecording(f"{name}: unsupported turnProtocol {game['turnProtocol']!r}")
        # Match generate_py_differential_fixture.py --explicit-turns on both sides.
        header["turnProtocol"] = game["turnProtocol"]
        state = state.model_copy(update={"rules_options": {"turnProtocol": game["turnProtocol"]}})
    out.write(_line(header))
    for number, played in enumerate(moves, 1):
        if not isinstance(played, dict):
            raise InvalidRecording(f"{name}: expected an object for move {number}")
        row = _position(state)
        move = Move.model_validate({**played, "id": str(number), "timestamp": "2026-01-01T00:00:00Z", "thinkTime": 0})
        try:
            state = GameEngine.apply_move(state, move, recorded_replay=True)
        except ValueError as error:
            out.write(_line({**row, "played": played, "refused": str(error)}))
            return
        out.write(_line({**row, "played": played}))
    # The final position has no played move. A null in the file is never an end marker.
    out.write(_line(_position(state)))


def compare(files: list[Path], only: str | None = None) -> dict[str, Any]:
    with subprocess.Popen(
        ["node", "--import", "tsx", "scripts/compare-allowed-moves.ts"],
        cwd=REPO,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as typescript:
        assert typescript.stdin and typescript.stdout
        try:
            for file in files:
                for game in json.loads(file.read_text()):
                    name = f"{file.name}: {game['board']} {game['players']}p seed {game['seed']}"
                    if only is None or only in name:
                        write_game(name, game, typescript.stdin)
        finally:
            # Finish the pipe even on a bad recording. Closing stdout first
            # causes Node to fail with EPIPE while sending its partial report.
            output, _ = typescript.communicate()
    if typescript.returncode:
        raise RuntimeError(f"The TypeScript half ended with {typescript.returncode}")
    return json.loads(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path, metavar="GAMES.json")
    parser.add_argument("--only", help="Only the games whose name holds this text, such as 'square8 2p'")
    args = parser.parse_args()

    try:
        report = compare(args.files, args.only)
    except InvalidRecording as error:
        parser.error(str(error))
    differences = report.pop("differences")
    print(json.dumps(report, indent=2))
    # The position with the fewest pieces on the board is the easiest one to check by hand.
    for difference in sorted(differences, key=lambda d: d["pieces"])[:5]:
        print(json.dumps(difference, indent=2))
    own, typescript = (resource.getrusage(w) for w in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
    seconds = [round(u.ru_utime + u.ru_stime, 1) for u in (own, typescript)]
    print(f"CPU seconds: Python {seconds[0]}, TypeScript {seconds[1]}")
    print(f"{len(differences)} positions differ")
    if not report["positions"]:
        print("No position was compared", file=sys.stderr)
        return 1
    return 1 if differences else 0


if __name__ == "__main__":
    sys.exit(main())
