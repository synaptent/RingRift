#!/usr/bin/env python3
"""Write random games played by the Python engine for the TS differential test.

Each game records every move and, after each move, a compact summary
(player to move, phase, status, winner, and a digest of the board and
player counts). tests/unit/PythonDifferentialReplay.test.ts replays the
moves with the TS engine and must reach the same summaries.

Usage: python scripts/generate_py_differential_fixture.py [--explicit-turns] [--small-180 | --qualification-160] OUT.json

The optional small-board cohorts write a separate new file for
scripts/verify-recorded-playback.ts. It never replaces a pinned fixture.

For other games, give the number per board and player count and the first
seed. These too always go to a new file. Name it before --boards, which
takes every name after it as a board:
  python scripts/generate_py_differential_fixture.py OUT.json --games 100 --first-seed 700000 --boards square8 hex8
--by-type draws the type of move before the move. Every allowed move stays
possible, but rare types such as recovery slides aren't drowned by the many
placements.
"""
import argparse
import hashlib
import json
import os
import random

from app.game_engine import GameEngine
from app.models import BoardType, GameStatus
from app.rules.core import hash_game_state
from app.training.initial_state import create_initial_state

BOARDS = ("square8", "hex8", "hexagonal", "square19")
SPECS = [(board, n, 1) for board in BOARDS for n in (2, 3, 4)]


# These are individual phase records, not turns. Hexagonal 4p seed 4000
# needs 1,542 records under R142, including the final forced eliminations.
# Keep a hard bound and require a real terminal outcome before writing.
MAX_ACTIONS = 2000


def digest(state) -> str:
    b = state.board
    body = {
        # Python lists rings bottom-first; the TS test reverses its own order to match.
        "stacks": sorted([k, list(v.rings)] for k, v in b.stacks.items()),
        "markers": sorted([k, v.player] for k, v in b.markers.items()),
        "collapsed": sorted([k, v] for k, v in b.collapsed_spaces.items()),
        "players": [[p.rings_in_hand, p.eliminated_rings] for p in state.players],
    }
    return hashlib.sha1(json.dumps(body, separators=(",", ":")).encode()).hexdigest()[:16]


def main(out_path: str, *, small_180: bool = False, qualification_160: bool = False,
         explicit_turns: bool = False, games_each: int | None = None, first_seed: int | None = None,
         boards: tuple[str, ...] = BOARDS, by_type: bool = False) -> None:
    if small_180 + qualification_160 + (games_each is not None) > 1:
        raise ValueError("Choose one differential cohort")
    if (games_each is None) != (first_seed is None):
        raise ValueError("The number of games and the first seed go together")
    if games_each is not None and os.path.exists(out_path):
        raise FileExistsError(out_path)  # Before the work, not after it
    specs = (
        [(board, n, 10 if n == 2 else 40) for board in ("square8", "hex8") for n in (2, 3, 4)]
        if small_180
        else SPECS
    )
    if qualification_160:
        specs = [(board, 2, 80) for board in ("square8", "hex8")]
    if games_each is not None:
        specs = [(board, n, games_each) for board in boards for n in (2, 3, 4)]
    games = []
    for board, n, count in specs:
        for g in range(count):
            seed = (121600 if qualification_160 else 1000 * n if first_seed is None else first_seed) + g
            rng = random.Random(seed)
            s = create_initial_state(board_type=BoardType(board), num_players=n)
            if explicit_turns:
                s = s.model_copy(update={"rules_options": {"turnProtocol": "explicit-v2"}})
            moves, states, fingerprints = [], [], []
            for _ in range(MAX_ACTIONS):
                if s.game_status != GameStatus.ACTIVE:
                    break
                p = s.current_player
                legal = GameEngine.get_valid_moves(s, p)
                if legal and by_type:
                    kind = rng.choice(list(dict.fromkeys(m.type for m in legal)))
                    legal = [m for m in legal if m.type == kind]
                m = rng.choice(legal) if legal else GameEngine.synthesize_bookkeeping_move(
                    GameEngine.get_phase_requirement(s, p), s
                )
                if m.move_number != len(moves) + 1:
                    raise ValueError(
                        f"{board} {n}p {seed}: expected move {len(moves) + 1}, "
                        f"got {m.move_number} ({m.type.value})"
                    )
                s = GameEngine.apply_move(s, m)
                if explicit_turns:
                    fingerprints.append(hashlib.sha256(hash_game_state(s).encode()).hexdigest()[:16])
                payload = json.loads(m.model_dump_json(by_alias=True, exclude_none=True))
                for key in ("id", "timestamp", "thinkTime"):
                    payload.pop(key, None)
                moves.append(payload)
                states.append([s.current_player, s.current_phase.value, s.game_status.value,
                               s.winner, digest(s)])
            if s.game_status != GameStatus.COMPLETED:
                problem = (
                    f"Game did not finish for {board} {n}p seed {seed} after {len(moves)} actions "
                    f"(phase={s.current_phase.value}, player={s.current_player}, "
                    f"eliminated={s.total_rings_eliminated}, stacks={len(s.board.stacks)})"
                )
                if games_each is None:
                    raise RuntimeError(problem)
                # One very long game must not cost the rest of a large batch. Its moves are still valid.
                print(problem)
            games.append({"board": board, "players": n, "seed": seed, "moves": moves, "states": states})
            if explicit_turns:
                games[-1].update(turnProtocol="explicit-v2", fingerprints=fingerprints)
    with open(out_path, "x" if explicit_turns or small_180 or qualification_160 or games_each is not None else "w") as f:
        json.dump(games, f, separators=(",", ":"))
    print("games", len(games), "moves", sum(len(g["moves"]) for g in games))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_path", metavar="OUT.json")
    cohorts = parser.add_mutually_exclusive_group()
    cohorts.add_argument("--small-180", action="store_true")
    cohorts.add_argument("--qualification-160", action="store_true")
    cohorts.add_argument("--games", type=int, metavar="N", help="Games per board and player count")
    parser.add_argument("--first-seed", type=int, metavar="S", help="Seed of the first game, with --games")
    parser.add_argument("--boards", nargs="+", choices=BOARDS, default=BOARDS, help="Boards, with --games")
    parser.add_argument("--by-type", action="store_true", help="Draw the type of move first, with --games")
    parser.add_argument("--explicit-turns", action="store_true", help="Private protocol, always writes a new file")
    args = parser.parse_args()
    if (args.games is None) != (args.first_seed is None):
        parser.error("--games and --first-seed go together")
    if args.by_type and args.games is None:
        parser.error("--by-type needs --games")
    main(args.out_path, small_180=args.small_180, qualification_160=args.qualification_160,
         explicit_turns=args.explicit_turns, games_each=args.games, first_seed=args.first_seed,
         boards=tuple(args.boards), by_type=args.by_type)
