#!/usr/bin/env python3
"""Convert gzipped or plain JSONL files from Hetzner to SQLite databases."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sqlite3
import tempfile
from pathlib import Path

JSONL_DIR = Path("data/tournaments/hetzner_sync")
OUTPUT_DIR = Path("data/games")


def _open_jsonl(jsonl_path: Path):
    """Open gzip-compressed or plain UTF-8 JSONL based on magic bytes."""
    with open(jsonl_path, "rb") as probe:
        magic = probe.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(jsonl_path, "rt", encoding="utf-8", errors="replace")
    return open(jsonl_path, encoding="utf-8", errors="replace")


def convert_jsonl_to_sqlite(
    jsonl_path: Path, output_db: Path, board_type: str, num_players: int
) -> tuple[int, int]:
    """Convert gzipped or plain JSONL atomically so failures preserve any prior DB."""
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"JSONL input not found: {jsonl_path}")

    output_db.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_db.parent),
        prefix=f".{output_db.name}.",
        suffix=".tmp.db",
    )
    os.close(fd)
    tmp_db = Path(tmp_name)

    conn = sqlite3.connect(str(tmp_db))
    try:
        c = conn.cursor()
        c.execute(
            """CREATE TABLE games (
                game_id TEXT PRIMARY KEY,
                board_type TEXT NOT NULL,
                num_players INTEGER NOT NULL,
                winner INTEGER,
                move_count INTEGER,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        c.execute(
            """CREATE TABLE moves (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                game_id TEXT NOT NULL,
                move_number INTEGER NOT NULL,
                board_state TEXT NOT NULL,
                move TEXT NOT NULL,
                outcome TEXT,
                ply_to_end INTEGER
            )"""
        )

        game_info: dict[str, dict[str, int | None]] = {}
        moves_inserted = 0
        lines_read = 0

        with _open_jsonl(jsonl_path) as handle:
            for line in handle:
                lines_read += 1
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    data = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if not isinstance(data, dict):
                    continue

                game_id = data.get("game_id", "")
                if not isinstance(game_id, str) or not game_id.strip():
                    continue

                state = data.get("state", {})
                outcome = data.get("outcome", {})
                raw_move_num = data.get("move_number", 0)
                move_num = raw_move_num if type(raw_move_num) is int and raw_move_num >= 0 else 0

                if game_id not in game_info:
                    raw_winner = outcome.get("winner") if isinstance(outcome, dict) else None
                    scores = outcome.get("scores", []) if isinstance(outcome, dict) else []
                    n_seats = len(scores) if isinstance(scores, list) and 2 <= len(scores) <= 4 else num_players
                    winner = (
                        raw_winner
                        if type(raw_winner) is int and 1 <= raw_winner <= n_seats
                        else None
                    )
                    game_info[game_id] = {
                        "winner": winner,
                        "num_players": n_seats,
                        "move_count": 0,
                    }

                prev_count = game_info[game_id]["move_count"] or 0
                game_info[game_id]["move_count"] = max(prev_count, move_num)

                c.execute(
                    """INSERT INTO moves (game_id, move_number, board_state, move, outcome, ply_to_end)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        game_id,
                        move_num,
                        json.dumps(state),
                        json.dumps(data.get("move", {})),
                        json.dumps(outcome),
                        data.get("ply_to_end", 0),
                    ),
                )
                moves_inserted += 1

                if moves_inserted % 50000 == 0:
                    conn.commit()
                    print(f"  {moves_inserted:,} moves, {len(game_info):,} games...")

        print(f"  Lines read: {lines_read}")

        for game_id, info in game_info.items():
            c.execute(
                'INSERT OR REPLACE INTO games VALUES (?, ?, ?, ?, ?, datetime("now"))',
                (game_id, board_type, info["num_players"], info["winner"], info["move_count"]),
            )

        conn.commit()
        c.execute("CREATE INDEX IF NOT EXISTS idx_moves_game ON moves(game_id)")
        c.execute("CREATE INDEX IF NOT EXISTS idx_games_type ON games(board_type, num_players)")
        conn.commit()
        conn.close()
        os.replace(tmp_db, output_db)
        return len(game_info), moves_inserted
    except Exception:
        conn.close()
        tmp_db.unlink(missing_ok=True)
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Hetzner JSONL files to SQLite databases.")
    parser.add_argument("--input-dir", type=Path, default=JSONL_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()

    files = [
        ("cpu_hexagonal_2p.jsonl", "hexagonal", 2),
        ("cpu_hexagonal_3p.jsonl", "hexagonal", 3),
        ("cpu_hexagonal_4p.jsonl", "hexagonal", 4),
        ("cpu_hex8_2p.jsonl", "hex8", 2),
        ("cpu_hex8_3p.jsonl", "hex8", 3),
        ("cpu_hex8_4p.jsonl", "hex8", 4),
        ("cpu_square8_2p.jsonl", "square8", 2),
        ("cpu_square8_3p.jsonl", "square8", 3),
        ("cpu_square8_4p.jsonl", "square8", 4),
        ("cpu_square19_2p.jsonl", "square19", 2),
        ("cpu_square19_3p.jsonl", "square19", 3),
        ("cpu_square19_4p.jsonl", "square19", 4),
    ]

    total_games = 0
    total_moves = 0

    for filename, board_type, num_players in files:
        jsonl_file = args.input_dir / filename
        if not jsonl_file.exists():
            gz_candidate = args.input_dir / f"{filename}.gz"
            if gz_candidate.exists():
                jsonl_file = gz_candidate
            else:
                print(f"Skipping {filename}")
                continue

        output_db = args.output_dir / f"hetzner_{board_type}_{num_players}p.db"
        print(f"\nConverting {jsonl_file.name} -> {output_db.name}")

        games, moves = convert_jsonl_to_sqlite(jsonl_file, output_db, board_type, num_players)
        print(f"  Final: {games:,} games, {moves:,} moves")
        total_games += games
        total_moves += moves

    print(f"\n=== TOTAL: {total_games:,} games, {total_moves:,} moves ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
