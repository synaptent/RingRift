"""End-to-end verification of post-#434 JSONL caller, harvester, and converter repairs.

Covers all 6 remaining JSONL callers on main (5a2b7a419):
1. scripts/auto_convert_gumbel.py — strict board/player globbing (no hex8/hexagonal
   or square8/square19 cross-mixing), repeatable --input flags (no missing-newline
   _combined_*.jsonl corruption or temp leak), real jsonl_to_npz.py execution from
   an arbitrary cwd, and zero-byte output not mistaken for already converted.
2. scripts/periodic_harvest.py — deterministic SHA-256 dedup fallback, dropping
   corrupt lines from both existing and new files so fail-closed #434 export succeeds,
   explicit cwd/PYTHONPATH for jsonl_to_npz.py, the full --data-path flag and a
   separate candidate --save-path for app.training.train.
3. scripts/harvest_local_training_data.py — non-dict JSON lines skipped without
   aborting the rest of the file, bool num_players rejected, and atomic output write.
4. scripts/chunked_jsonl_converter.py — filename-first board detection (parent dir
   named 'hex*' no longer misclassifies square8), non-dict JSON lines do not crash
   read_jsonl_chunked, invalid moves/num_players/winner/config-mismatch records
   rejected cleanly (no ZeroDivisionError or metadata=None AttributeError), filtered-out
   files NOT marked converted in .jsonl_converted, and atomic marker persistence.
5. scripts/p2p/orchestrators/process_spawner_orchestrator.py — uses --input-dir when
   export input_path is a directory and --input when it is a file.
6. scripts/retrain_d10_fresh.sh — bash -n clean, set -euo pipefail active, zero eval.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.game_engine import GameEngine
from app.models import BoardType, GamePhase, GameStatus, MarkerInfo, Move, Position, RingStack
from app.rules.serialization import serialize_game_state, serialize_move
from app.training.initial_state import create_initial_state
from scripts import (
    auto_convert_gumbel as acg,
    auto_export_training_data as aetd,
    chunked_jsonl_converter as cjc,
    convert_hetzner_jsonl as chj,
    harvest_local_training_data as hltd,
    periodic_harvest as ph,
)

AI_SERVICE_ROOT = Path(__file__).resolve().parents[2]


def _build_legal_3p_square8_record(game_id: str, extra_marker: tuple[int, int] | None = None) -> dict:
    """Build a compact, 100% legal completed 3P Square8 JSONL record for real export.

    extra_marker makes another game of it, as each game is only used once.
    """
    s = create_initial_state(BoardType.SQUARE8, num_players=3).model_copy(deep=True)
    s.victory_threshold = 6
    for idx, (elims, terr) in enumerate(((0, 0), (5, 2), (2, 1))):
        s.players[idx].rings_in_hand = 2
        s.players[idx].eliminated_rings = elims
        s.players[idx].territory_spaces = terr
    s.total_rings_eliminated = 7
    s.board.eliminated_rings = {"1": 0, "2": 5, "3": 2}
    for idx, (x, y) in enumerate(((0, 0), (0, 7), (7, 0))):
        s.board.stacks[f"{x},{y}"] = RingStack(
            position=Position(x=x, y=y),
            rings=[idx + 1, idx + 1],
            stackHeight=2,
            capHeight=2,
            controllingPlayer=idx + 1,
        )
    s.board.stacks["3,1"] = RingStack(
        position=Position(x=3, y=1),
        rings=[2, 2],
        stackHeight=2,
        capHeight=2,
        controllingPlayer=2,
    )
    s.board.markers["3,3"] = MarkerInfo(position=Position(x=3, y=3), player=2, type="regular")
    if extra_marker:
        x, y = extra_marker
        s.board.markers[f"{x},{y}"] = MarkerInfo(position=Position(x=x, y=y), player=1, type="regular")
    s.total_rings_in_play = (
        sum(p.rings_in_hand for p in s.players)
        + sum(len(st.rings) for st in s.board.stacks.values())
    )

    cur = s
    moves: list[Move] = []
    seats_acted: set[int] = set()
    place_targets = {1: Position(x=0, y=2), 2: Position(x=2, y=7), 3: Position(x=7, y=2)}

    for _ in range(40):
        if cur.game_status == GameStatus.COMPLETED:
            break
        req = GameEngine.get_phase_requirement(cur, cur.current_player)
        if req is not None:
            move = GameEngine.synthesize_bookkeeping_move(req, cur)
        else:
            vm = GameEngine.get_valid_moves(cur, cur.current_player)
            chosen: Move | None = None
            if len(seats_acted) == 3 and cur.current_player == 2:
                if cur.current_phase == GamePhase.RING_PLACEMENT:
                    chosen = next((c for c in vm if c.type.value == "skip_placement"), None)
                elif cur.current_phase == GamePhase.MOVEMENT:
                    chosen = next(
                        (
                            c
                            for c in vm
                            if c.type.value == "move_stack"
                            and c.from_pos == Position(x=3, y=1)
                            and c.to == Position(x=3, y=3)
                        ),
                        None,
                    )
            if chosen is None:
                if cur.current_phase == GamePhase.RING_PLACEMENT:
                    pt = place_targets[cur.current_player]
                    chosen = next(
                        (
                            c
                            for c in vm
                            if c.type.value == "place_ring"
                            and c.to == pt
                            and c.placement_count in (None, 1)
                        ),
                        None,
                    )
                    if chosen is None:
                        chosen = next((c for c in vm if c.type.value == "skip_placement"), None)
                elif cur.current_phase == GamePhase.MOVEMENT:
                    chosen = next(
                        (
                            c
                            for c in vm
                            if c.type.value == "move_stack"
                            and c.from_pos != Position(x=3, y=1)
                            and c.to != Position(x=3, y=3)
                        ),
                        None,
                    )
            move = chosen or vm[0]
        seats_acted.add(cur.current_player)
        cur = GameEngine.apply_move(cur, move, trace_mode=False, recorded_replay=True)
        moves.append(move)

    assert cur.game_status == GameStatus.COMPLETED and cur.winner == 2
    return {
        "game_id": game_id,
        "board_type": "square8",
        "num_players": 3,
        "winner": cur.winner,
        "status": "completed",
        "initial_state": serialize_game_state(s),
        "final_state": serialize_game_state(cur),
        "moves": [serialize_move(m) for m in moves],
    }


def test_auto_convert_gumbel_isolated_globs_and_real_multi_input_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """find_gumbel_files never cross-mixes hex8/hexagonal or square8/square19; multi-file
    conversion handles files without trailing newlines cleanly via repeatable --input."""
    sp = tmp_path / "selfplay"
    sp.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()

    rec1 = _build_legal_3p_square8_record("acg-sq8-1")
    rec2 = _build_legal_3p_square8_record("acg-sq8-2", (5, 4))

    # Deliberately omit trailing newline on f1 (previously caused '}{' JSON corruption!)
    f_sq8_a = sp / "gumbel_square8_3p_a.jsonl"
    f_sq8_b = sp / "gumbel_square8_3p_b.jsonl"
    f_sq8_a.write_text(json.dumps(rec1), encoding="utf-8")
    f_sq8_b.write_text(json.dumps(rec2), encoding="utf-8")

    # Neighboring configs that previously cross-matched via board[:3] ('squ*' / 'hex*')!
    (sp / "gumbel_square19_3p.jsonl").write_text("{invalid json}\n", encoding="utf-8")
    (sp / "gumbel_hex8_3p.jsonl").write_text('{"board_type":"hex8"}\n', encoding="utf-8")
    (sp / "gumbel_hexagonal_3p.jsonl").write_text('{"board_type":"hexagonal"}\n', encoding="utf-8")

    sq8_files = acg.find_gumbel_files(sp, "square8", 3)
    sq19_files = acg.find_gumbel_files(sp, "square19", 3)
    hex8_files = acg.find_gumbel_files(sp, "hex8", 3)
    hex_files = acg.find_gumbel_files(sp, "hexagonal", 3)

    assert [p.name for p in sq8_files] == ["gumbel_square8_3p_a.jsonl", "gumbel_square8_3p_b.jsonl"]
    assert [p.name for p in sq19_files] == ["gumbel_square19_3p.jsonl"]
    assert [p.name for p in hex8_files] == ["gumbel_hex8_3p.jsonl"]
    assert [p.name for p in hex_files] == ["gumbel_hexagonal_3p.jsonl"]

    # Zero-byte stale artifact must NOT skip conversion
    target_npz = out_dir / "gumbel_square8_3p.npz"
    target_npz.write_bytes(b"")

    # Run from an unrelated cwd to prove SCRIPT_DIR / PYTHONPATH handling works
    monkeypatch.chdir(tmp_path)
    results = acg.check_and_convert(sp, out_dir, target_games=2, force=False)
    assert results["square8_3p"] == {"status": "converted", "games": 2}
    assert results["square19_3p"]["status"] == "waiting"
    assert target_npz.is_file() and target_npz.stat().st_size > 0
    # Must NOT leave behind a leaked _combined_*.jsonl file
    assert not list(out_dir.glob("_combined_*.jsonl"))

    with np.load(target_npz, allow_pickle=True) as data:
        assert len(data["values"]) == 2 * len(rec1["moves"])
        np.testing.assert_allclose(data["values_mp"][0], np.array([-1.0, 1.0, 0.0, 0.0], dtype=np.float32))

    # Negative control: corrupt record in second file fails closed cleanly
    f_sq8_b.write_text("{corrupt\n", encoding="utf-8")
    prior_bytes = target_npz.read_bytes()
    assert not acg.convert_to_npz([f_sq8_a, f_sq8_b], target_npz, "square8", 3)
    assert target_npz.read_bytes() == prior_bytes


def test_periodic_harvest_dedup_real_export_and_train_data_path_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_merge_accumulated drops corrupt lines and deduplicates deterministically;
    _trigger_training runs real #434 jsonl_to_npz.py and passes --data-path (not --data)."""
    rec1 = _build_legal_3p_square8_record("ph-1")
    rec2 = _build_legal_3p_square8_record("ph-2", (5, 4))
    rec_noid = dict(_build_legal_3p_square8_record("ph-noid", (4, 5)))
    rec_noid.pop("game_id")

    cfg = ph.HarvestConfig(
        board_type="square8",
        num_players=3,
        data_dir=tmp_path / "selfplay",
        harvest_dir=tmp_path / "harvested",
        training_dir=tmp_path / "training",
        log_dir=tmp_path / "logs",
        min_new_games_for_training=1,
    )
    harvester = ph.PeriodicHarvester(cfg)
    harvester._setup_directories()

    # Pre-populate accumulated file with valid record, corrupt JSON, non-dict JSON, and id-less record
    cfg.accumulated_file.write_text(
        json.dumps(rec1) + "\n{corrupt prior line\n[1,2,3]\n" + json.dumps(rec_noid) + "\n",
        encoding="utf-8",
    )
    harvest_file = tmp_path / "new_harvest.jsonl"
    harvest_file.write_text(
        json.dumps(rec1) + "\n" + json.dumps(rec_noid) + "\n" + json.dumps(rec2) + "\n{bad new\n",
        encoding="utf-8",
    )

    new_unique, total = harvester._merge_accumulated(harvest_file)
    assert (new_unique, total) == (1, 3)
    # Every line in accumulated_file is now valid JSON dict (zero corrupt lines leaked!)
    lines = [json.loads(ln) for ln in cfg.accumulated_file.read_text().splitlines() if ln.strip()]
    assert len(lines) == 3 and all(isinstance(x, dict) for x in lines)

    # Verify _trigger_training runs real jsonl_to_npz.py from unrelated cwd and passes --data-path
    monkeypatch.chdir(tmp_path)
    launched_cmds: list[list[str]] = []
    real_popen = ph.subprocess.Popen

    def _selective_popen(cmd, *args, **kwargs):
        if isinstance(cmd, list) and "app.training.train" in cmd:
            launched_cmds.append(cmd)
            return SimpleNamespace(pid=424242)
        return real_popen(cmd, *args, **kwargs)

    monkeypatch.setattr(ph.subprocess, "Popen", _selective_popen)
    pid = harvester._trigger_training()
    assert pid == 424242
    assert len(launched_cmds) == 1
    train_cmd = launched_cmds[0]
    assert "--data-path" in train_cmd
    assert "--data" not in train_cmd
    npz_arg = Path(train_cmd[train_cmd.index("--data-path") + 1])
    assert npz_arg.is_file() and npz_arg.stat().st_size > 0
    with np.load(npz_arg, allow_pickle=True) as data:
        assert len(data["values"]) == 3 * len(rec1["moves"])


def test_harvest_local_training_data_survives_non_dict_and_writes_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Non-dict JSON lines do not abort file streaming, and write errors preserve prior output."""
    src = tmp_path / "mixed.jsonl"
    src.write_text(
        "[1, 2, 3]\n"
        "null\n"
        '{"board_type": "square8", "num_players": true, "game_id": "bool-np"}\n'
        '{"board_type": "square8", "num_players": 3, "game_id": "valid-after-bad"}\n',
        encoding="utf-8",
    )
    games = list(hltd.stream_games_from_file(src, "square8", 3))
    assert [g["game_id"] for g in games] == ["valid-after-bad"]

    # Negative control: failure during os.replace preserves existing output_file byte-for-byte
    out_file = tmp_path / "out.jsonl"
    out_file.write_text("PRIOR_HARVEST\n", encoding="utf-8")
    sp_dir = tmp_path / "selfplay" / "square8_3p"
    sp_dir.mkdir(parents=True)
    (sp_dir / "games.jsonl").write_text(
        json.dumps(
            {
                "game_id": "g1",
                "board_type": "square8",
                "num_players": 3,
                "status": "completed",
                "winner": 2,
                "moves": [{"type": "place_ring"}] * 20,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(hltd.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        hltd.harvest_local_data(tmp_path, "square8", 3, 0.0, 10, out_file, shuffle_files=False)
    assert out_file.read_text(encoding="utf-8") == "PRIOR_HARVEST\n"
    assert not list(tmp_path.glob(".*.tmp"))


def test_chunked_jsonl_converter_safety_filtering_and_marker_integrity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Filename-first board detection, non-dict survival, malformed record rejection,
    and filtered-out files NOT marked in .jsonl_converted."""
    # Parent directory named 'hex_workspace' must not misclassify square8_3p.jsonl!
    root = tmp_path / "hex_workspace"
    in_dir = root / "selfplay"
    out_dir = root / "games"
    in_dir.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    sq8_file = in_dir / "gumbel_square8_3p.jsonl"
    hex8_file = in_dir / "gumbel_hex8_3p.jsonl"
    assert cjc.detect_board_type(sq8_file) == ("square8", 3)
    assert cjc.detect_board_type(hex8_file) == ("hex8", 3)

    # Include non-dict line, num_players=0 (ZeroDivisionError hazard), metadata=None,
    # non-list moves, bool winner, mismatched board_type, and one valid completed record.
    sq8_file.write_text(
        "[1, 2, 3]\n"
        '{"game_id":"z0","status":"completed","board_type":"square8","num_players":0,"moves":[{"player":1,"type":"place_ring"}]}\n'
        '{"game_id":"str_moves","status":"completed","board_type":"square8","num_players":3,"moves":"not_a_list"}\n'
        '{"game_id":"bool_win","status":"completed","board_type":"square8","num_players":3,"winner":true,"moves":[{"player":1,"type":"place_ring"}]}\n'
        '{"game_id":"wrong_board","status":"completed","board_type":"hex8","num_players":3,"winner":2,"moves":[{"player":1,"type":"place_ring"}]}\n'
        '{"game_id":"good_sq8","status":"completed","board_type":"square8","num_players":3,"winner":2,"metadata":null,"moves":[{"player":1,"type":"place_ring"},{"player":2,"type":"move_stack"}]}\n',
        encoding="utf-8",
    )
    hex8_file.write_text(
        '{"game_id":"good_hex8","status":"completed","board_type":"hex8","num_players":3,"winner":3,"moves":[{"player":1,"type":"place_ring"},{"player":2,"type":"move_stack"}]}\n',
        encoding="utf-8",
    )

    # Run CLI filtered to hex8 3p ONLY -> must convert hex8_file and NOT mark sq8_file converted!
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chunked_jsonl_converter.py",
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--board-type",
            "hex8",
            "--num-players",
            "3",
            "--workers",
            "1",
        ],
    )
    assert cjc.main() == 0
    marker = root / ".jsonl_converted"
    marked = cjc.load_marker_file(marker)
    assert "selfplay/gumbel_hex8_3p.jsonl" in marked
    assert "selfplay/gumbel_square8_3p.jsonl" not in marked

    # Second pass without filter must still pick up sq8_file and store ONLY good_sq8 cleanly
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "chunked_jsonl_converter.py",
            "--input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--workers",
            "1",
        ],
    )
    assert cjc.main() == 0
    with sqlite3.connect(out_dir / "jsonl_converted_square8_3p.db") as conn:
        rows = conn.execute("SELECT game_id, board_type, num_players, winner FROM games").fetchall()
    assert rows == [("gumbel_square8_3p_good_sq8", "square8", 3, 2)]


def test_process_spawner_uses_input_dir_for_directories_and_retrain_script_syntax(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ProcessSpawnerOrchestrator selects --input-dir for directory paths and --input for files;
    retrain_d10_fresh.sh passes bash -n with pipefail and no eval."""
    import asyncio
    import threading

    from scripts.p2p.orchestrators.process_spawner_orchestrator import ProcessSpawnerOrchestrator

    spawner = ProcessSpawnerOrchestrator.__new__(ProcessSpawnerOrchestrator)
    spawner._p2p = SimpleNamespace(
        node_id="test-node",
        jobs_lock=threading.Lock(),
        local_jobs={},
    )
    spawner._log_info = lambda msg: None
    spawner._save_state = lambda: None
    spawner._local_jobs_started = 0
    spawner._get_ai_service_path = lambda: str(AI_SERVICE_ROOT)
    spawner._get_script_path = lambda name: str(AI_SERVICE_ROOT / "scripts" / name)

    captured_cmds: list[list[str]] = []

    def _fake_popen(cmd, **kwargs):
        captured_cmds.append(cmd)
        return SimpleNamespace(pid=9999)

    in_dir = tmp_path / "jsonl_dir"
    in_dir.mkdir()
    in_file = tmp_path / "single.jsonl"
    in_file.write_text("{}\n", encoding="utf-8")

    with monkeypatch.context() as mp:
        mp.setattr(subprocess, "Popen", _fake_popen)
        for src_path in (in_dir, in_file):
            asyncio.run(
                spawner._start_data_export_job(
                    job_id=f"j-{src_path.name}",
                    job_type="data_export",
                    board_type="square8",
                    num_players=3,
                    export_params={
                        "is_jsonl": True,
                        "input_path": str(src_path),
                        "output_path": str(tmp_path / f"out_{src_path.name}.npz"),
                        "max_games": 50,
                    },
                )
            )

    assert "--input-dir" in captured_cmds[0] and "--input" not in captured_cmds[0]
    assert "--input" in captured_cmds[1] and "--input-dir" not in captured_cmds[1]

    # Verify retrain_d10_fresh.sh syntax and hardening
    retrain_sh = AI_SERVICE_ROOT / "scripts" / "retrain_d10_fresh.sh"
    res = subprocess.run(["bash", "-n", str(retrain_sh)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    text = retrain_sh.read_text(encoding="utf-8")
    assert "set -euo pipefail" in text
    assert "eval $CMD" not in text


def test_convert_hetzner_jsonl_handles_plain_and_gzip_atomically(tmp_path: Path) -> None:
    """Plain .jsonl and .jsonl.gz both convert cleanly; corrupt gzip preserves prior DB."""
    import gzip

    plain = tmp_path / "cpu_square8_3p.jsonl"
    plain.write_text(
        "[1, 2, 3]\n"
        '{"game_id":"h1","move_number":1,"state":{"a":1},"move":{"t":"p"},"outcome":{"winner":2,"scores":[0,1,0]}}\n'
        '{"game_id":"h1","move_number":2,"state":{"a":2},"move":{"t":"m"},"outcome":{"winner":2,"scores":[0,1,0]}}\n'
        '{"game_id":"h2","move_number":1,"state":{},"move":{},"outcome":{"winner":99,"scores":[0,0,0]}}\n',
        encoding="utf-8",
    )
    out_db = tmp_path / "hetzner_square8_3p.db"
    games, moves = chj.convert_jsonl_to_sqlite(plain, out_db, "square8", 3)
    assert (games, moves) == (2, 3)
    with sqlite3.connect(out_db) as conn:
        rows = conn.execute("SELECT game_id, num_players, winner, move_count FROM games ORDER BY game_id").fetchall()
    assert rows == [("h1", 3, 2, 2), ("h2", 3, None, 1)]

    # Gzipped file also works
    gz_file = tmp_path / "cpu_hex8_4p.jsonl.gz"
    with gzip.open(gz_file, "wt", encoding="utf-8") as fh:
        fh.write('{"game_id":"g1","move_number":1,"state":{},"move":{},"outcome":{"winner":4,"scores":[0,0,0,1]}}\n')
    out_gz_db = tmp_path / "hetzner_hex8_4p.db"
    assert chj.convert_jsonl_to_sqlite(gz_file, out_gz_db, "hex8", 4) == (1, 1)

    # Negative control: corrupt gzip must preserve pre-existing DB byte-for-byte
    import zlib
    prior_bytes = out_db.read_bytes()
    bad_gz = tmp_path / "corrupt.jsonl.gz"
    bad_gz.write_bytes(b"\x1f\x8b\x08\x00corrupt_truncated_payload")
    with pytest.raises((OSError, EOFError, zlib.error)):
        chj.convert_jsonl_to_sqlite(bad_gz, out_db, "square8", 3)
    assert out_db.read_bytes() == prior_bytes
    assert not list(tmp_path.glob(".*.tmp.db"))


def test_auto_export_training_data_globs_configs_counts_and_noncanonical_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Intermediate '*' globs resolve; schemas without
    excluded_from_training count cleanly; allow_noncanonical prefixes experimental_."""
    sp_dir = tmp_path / "selfplay"
    agg_db = sp_dir / "aggregated" / "node1" / "diverse_synced" / "hex_2p.db"
    agg_db.parent.mkdir(parents=True)
    with sqlite3.connect(agg_db) as conn:
        conn.execute("CREATE TABLE games (game_id TEXT PRIMARY KEY, game_status TEXT)")
        conn.execute("INSERT INTO games VALUES ('g1', 'completed'), ('g2', 'active')")
        conn.commit()

    monkeypatch.setattr(aetd, "SELFPLAY_DIR", sp_dir)
    monkeypatch.setattr(aetd, "TRAINING_DIR", tmp_path / "training")
    (tmp_path / "training").mkdir()
    hex2_cfg = next(c for c in aetd.DEFAULT_CONFIGS if c.board_type == "hexagonal" and c.num_players == 2)
    found = aetd.find_databases(hex2_cfg)
    assert found == [agg_db]
    assert aetd.count_available_games(found) == 1

    # Verify allow_noncanonical automatically prefixes output with experimental_
    captured: list[list[str]] = []

    def _fake_run(cmd, **kw):
        captured.append(cmd)
        out = Path(cmd[cmd.index("--output") + 1])
        out.write_bytes(b"NPZ")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(aetd.subprocess, "run", _fake_run)
    nc_cfg = aetd.ExportConfig(
        board_type="square8",
        num_players=3,
        output_prefix="sq8_3p",
        allow_noncanonical=True,
    )
    ok, out_path = aetd.run_export(nc_cfg, [agg_db])
    assert ok and Path(out_path).name.startswith("experimental_sq8_3p_auto_")
    assert "--allow-noncanonical" in captured[0]


@pytest.mark.parametrize("fault", ["parameter", "second_insert"])
def test_no_partial_game_after_rejected_move(tmp_path: Path, fault: str) -> None:
    """Codex CALLERS-434 regression: an unbindable or aborted second move must roll back
    the parent row atomically so a corrected retry inserts cleanly instead of deduping."""
    db = tmp_path / "scratch.db"
    conn = cjc.get_db_connection(db)
    try:
        one = {"player": 1, "type": "place_ring"}
        two = {"player": 2, "type": "move_stack"}
        base = {"status": "completed", "board_type": "square8", "num_players": 3, "winner": 1}
        clean = dict(base, game_id="ok", moves=[one])
        corrected = dict(base, game_id="repair", moves=[one, two])
        bad = corrected
        if fault == "parameter":
            bad = dict(corrected, moves=[one, dict(two, player=[])])
        else:
            conn.execute(
                """
                CREATE TEMP TRIGGER reject_second BEFORE INSERT ON game_moves
                WHEN NEW.game_id = 'fixture_repair' AND NEW.move_number = 1
                BEGIN SELECT RAISE(ABORT, 'test rejects second move'); END
                """
            )
        args = (conn, "fixture.jsonl", "fixture", "square8", 3)
        assert cjc.process_chunk([clean, bad], *args) == (1, 0, 1)
        with sqlite3.connect(db) as reader:
            assert reader.execute("SELECT game_id FROM games").fetchall() == [("fixture_ok",)]
            assert reader.execute("SELECT game_id FROM game_moves").fetchall() == [("fixture_ok",)]
        conn.execute("DROP TRIGGER IF EXISTS reject_second")
        assert cjc.process_chunk([corrected], *args) == (1, 0, 0)
        assert cjc.process_chunk([corrected], *args) == (0, 1, 0)
        assert conn.execute(
            "SELECT COUNT(*) FROM game_moves WHERE game_id = ?", ("fixture_repair",)
        ).fetchone() == (2,)
    finally:
        conn.close()


@pytest.mark.parametrize("num_players", [2, 3, 4])
def test_periodic_harvest_relative_roots_stale_npz_and_isolated_candidate_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, num_players: int
) -> None:
    """Codex CALLERS-434 regression: relative defaults anchor to caller cwd (never colliding
    with a second root), stale pre-existing NPZ is never reused, --save-path targets an
    isolated candidate file (never canonical_*.pth), and --multi-player matches num_players."""
    caller_root = tmp_path / "caller_root"
    other_root = tmp_path / "other_root"
    caller_root.mkdir()
    other_root.mkdir()

    # Populate distinct sentinel content under the same relative paths in two roots.
    for root, label in ((caller_root, "CALLER"), (other_root, "OTHER")):
        (root / "data" / "harvested").mkdir(parents=True)
        (root / "data" / "training").mkdir(parents=True)
        (root / "logs").mkdir(parents=True)
        (root / "data" / "harvested" / f"accumulated_square8_{num_players}p.jsonl").write_text(
            json.dumps({"game_id": f"{label}-1"}) + "\n", encoding="utf-8"
        )

    monkeypatch.chdir(caller_root)
    monkeypatch.setattr(ph, "PROJECT_ROOT", other_root)

    # Default relative HarvestConfig must resolve against caller_root once.
    cfg = ph.HarvestConfig(board_type="square8", num_players=num_players)
    harvester = ph.PeriodicHarvester(cfg)
    harvester.timestamp = "20261223_050000"

    # Pre-create a stale non-empty file at the base NPZ name; a no-op converter
    # returning 0 MUST NOT reuse it!
    stale_npz = caller_root / "data" / "training" / f"accumulated_square8_{num_players}p_20261223_050000.npz"
    stale_npz.write_bytes(b"STALE_SENTINEL")

    def _noop_converter(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(ph.subprocess, "run", _noop_converter)
    assert harvester._trigger_training() is None
    assert stale_npz.read_bytes() == b"STALE_SENTINEL"

    # Now mock a real converter writing to --output and capture train_cmd.
    convert_cmds: list[list[str]] = []
    train_cmds: list[list[str]] = []

    def _writing_converter(cmd, **kw):
        convert_cmds.append(cmd)
        out_path = Path(cmd[cmd.index("--output") + 1])
        out_path.write_bytes(b"FRESH_NPZ")
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    def _fake_popen(cmd, **kw):
        train_cmds.append(cmd)
        return SimpleNamespace(pid=77700 + num_players)

    monkeypatch.setattr(ph.subprocess, "run", _writing_converter)
    monkeypatch.setattr(ph.subprocess, "Popen", _fake_popen)
    monkeypatch.chdir(other_root)  # Even after chdir, anchored paths must stay in caller_root!

    pid = harvester._trigger_training()
    assert pid == 77700 + num_players
    assert len(convert_cmds) == 1 and len(train_cmds) == 1

    conv_in = Path(convert_cmds[0][convert_cmds[0].index("--input") + 1])
    conv_out = Path(convert_cmds[0][convert_cmds[0].index("--output") + 1])
    train_in = Path(train_cmds[0][train_cmds[0].index("--data-path") + 1])
    save_path = Path(train_cmds[0][train_cmds[0].index("--save-path") + 1])

    assert conv_in.is_absolute() and conv_in == (caller_root / "data" / "harvested" / f"accumulated_square8_{num_players}p.jsonl").resolve()
    assert conv_out.is_absolute() and conv_out == train_in and conv_out != stale_npz.resolve()
    assert save_path.is_absolute() and "candidate_" in save_path.name and "canonical_" not in save_path.name
    if num_players >= 3:
        assert "--multi-player" in train_cmds[0]
    else:
        assert "--multi-player" not in train_cmds[0]


def test_auto_convert_gumbel_resolves_relative_paths_and_rejects_stale_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex CALLERS-434 regression: find_gumbel_files returns absolute paths, and convert_to_npz
    stages to a fresh sibling file so a no-op converter cannot silently reuse a stale NPZ."""
    caller_root = tmp_path / "caller"
    other_root = tmp_path / "other"
    (caller_root / "sp").mkdir(parents=True)
    (caller_root / "out").mkdir(parents=True)
    (other_root / "sp").mkdir(parents=True)
    (caller_root / "sp" / "gumbel_hex8_3p_1.jsonl").write_text('{"game_id":"a"}\n', encoding="utf-8")

    monkeypatch.chdir(caller_root)
    monkeypatch.setattr(acg, "PROJECT_ROOT", other_root)

    found = acg.find_gumbel_files(Path("sp"), "hex8", 3)
    assert len(found) == 1 and found[0].is_absolute() and found[0] == (caller_root / "sp" / "gumbel_hex8_3p_1.jsonl").resolve()

    stale = Path("out/gumbel_hex8_3p.npz")
    stale.write_bytes(b"OLD_STALE_NPZ")

    # Converter returning 0 without writing temp output must fail and keep stale file untouched
    monkeypatch.setattr(
        acg.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )
    assert acg.convert_to_npz(found, stale, "hex8", 3) is False
    assert stale.read_bytes() == b"OLD_STALE_NPZ"


def test_chunked_jsonl_converter_cli_does_not_mark_partial_import_complete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Codex CALLERS-434 marker regression: a file with invalid > 0 must NOT be added to
    .jsonl_converted; once corrected (invalid == 0) it is marked complete and omitted on
    subsequent default scans, while filtered files and unrelated markers remain unchanged."""
    input_dir = tmp_path / "selfplay"
    output_dir = tmp_path / "games"
    input_dir.mkdir()
    output_dir.mkdir()

    # Selected regular synthetic file (> 100 bytes) + filtered-out config file (> 100 bytes)
    selected = input_dir / "square8_3p_retry.jsonl"
    selected.write_text('{"game_id":"g1","padding":"' + ("x" * 120) + '"}\n', encoding="utf-8")
    filtered = input_dir / "hex8_2p_other.jsonl"
    filtered.write_text('{"game_id":"g2","padding":"' + ("y" * 120) + '"}\n', encoding="utf-8")

    marker_path = input_dir.parent / ".jsonl_converted"
    unrelated_marker = "selfplay/unrelated_prior_done.jsonl"
    cjc.save_marker_file(marker_path, {unrelated_marker})

    selected_rel = str(selected.relative_to(input_dir.parent))
    filtered_rel = str(filtered.relative_to(input_dir.parent))

    # Controlled stub: run 1 returns (path, 1, 0, 1) for selected -> partial import;
    # run 2 returns (path, 1, 1, 0) for selected -> clean retry.
    call_outcomes = [
        (str(selected), 1, 0, 1),
        (str(selected), 1, 1, 0),
    ]
    call_idx = 0

    def _stub_process_file(fp: Path, out_d: Path, chunk_sz: int, bt_filter=None, np_filter=None):
        nonlocal call_idx
        if fp == selected:
            res = call_outcomes[call_idx]
            call_idx += 1
            return res
        return str(fp), 0, 0, 0

    monkeypatch.setattr(cjc, "process_file", _stub_process_file)
    argv = [
        "chunked_jsonl_converter.py",
        "--input-dir",
        str(input_dir),
        "--output-dir",
        str(output_dir),
        "--board-type",
        "square8",
        "--num-players",
        "3",
        "--workers",
        "1",
    ]

    # Step 1: partial import (invalid=1) -> selected NOT marked, unrelated marker preserved,
    # filtered file NOT marked, default scan still includes selected.
    monkeypatch.setattr(sys, "argv", argv)
    assert cjc.main() == 0
    markers_after_1 = cjc.load_marker_file(marker_path)
    assert unrelated_marker in markers_after_1
    assert selected_rel not in markers_after_1
    assert filtered_rel not in markers_after_1
    assert selected in cjc.scan_jsonl_files(input_dir, markers_after_1)

    # Step 2: corrected retry (invalid=0) -> selected IS now marked, unrelated preserved,
    # filtered still unmarked.
    monkeypatch.setattr(sys, "argv", argv)
    assert cjc.main() == 0
    markers_after_2 = cjc.load_marker_file(marker_path)
    assert unrelated_marker in markers_after_2
    assert selected_rel in markers_after_2
    assert filtered_rel not in markers_after_2

    # Step 3: third default scan omits selected (while filtered stays unmarked/scannable).
    scan_3 = cjc.scan_jsonl_files(input_dir, markers_after_2)
    assert selected not in scan_3
    assert filtered in scan_3


def _square8_game(game_id: str) -> str:
    move = {"type": "place_ring", "player": 1, "phase": "ring_placement", "to": {"x": 1, "y": 1}}
    game = {"game_id": game_id, "board_type": "square8", "num_players": 2, "status": "completed"}
    return json.dumps({**game, "winner": 1, "moves": [move], "padding": "x" * 120})


def _run_converter(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[set[str], set[str]]:
    """Run the real converter and return the marked files and the stored game ids."""
    argv = ["chunked_jsonl_converter.py", "--input-dir", str(root / "selfplay")]
    monkeypatch.setattr(sys, "argv", [*argv, "--output-dir", str(root / "games"), "--workers", "1"])
    assert cjc.main() == 0
    with sqlite3.connect(root / "games" / "jsonl_converted_square8_2p.db") as conn:
        games = {row[0] for row in conn.execute("SELECT game_id FROM games")}
    return cjc.load_marker_file(root / ".jsonl_converted"), games


@pytest.mark.parametrize("damaged", ['{"game_id": "g2", "mov', "[1, 2]"])
def test_converter_reads_a_file_with_a_damaged_line_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damaged: str
) -> None:
    """A file caught while it is still being written must be picked up again when complete."""
    source = tmp_path / "selfplay" / "square8_2p_growing.jsonl"
    source.parent.mkdir()
    (tmp_path / "games").mkdir()

    source.write_text(_square8_game("g1") + "\n" + damaged, encoding="utf-8")
    marked, games = _run_converter(tmp_path, monkeypatch)
    assert marked == set()
    assert games == {"square8_2p_growing_g1"}

    source.write_text(_square8_game("g1") + "\n" + _square8_game("g2") + "\n", encoding="utf-8")
    marked, games = _run_converter(tmp_path, monkeypatch)
    assert marked == {"selfplay/square8_2p_growing.jsonl"}
    assert games == {"square8_2p_growing_g1", "square8_2p_growing_g2"}


def test_converter_counts_a_read_error_as_invalid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Records read before the error are kept, and the file does not count as clean."""

    def _failing_open(_path: Path):
        def _lines():
            yield _square8_game("g1") + "\n"
            raise OSError("disk error")

        return contextlib.closing(_lines())

    monkeypatch.setattr(cjc, "open_jsonl_file", _failing_open)
    result = cjc.process_file(tmp_path / "square8_2p_bad.jsonl", tmp_path, 1000)
    assert result[1:] == (1, 0, 1)
