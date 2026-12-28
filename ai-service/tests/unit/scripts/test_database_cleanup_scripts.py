"""Tests for the scripts that merge, clean and aggregate game databases."""

import json
import sqlite3
import sys
from contextlib import closing

import pytest

from app.db import GameReplayDB
from app.game_engine import GameEngine
from app.models import BoardType
from app.training.initial_state import create_initial_state
from scripts import (
    aggregate_cluster_dbs,
    cleanup_corrupt_games,
    cluster_cleanup_corrupt_data,
    merge_game_dbs,
)


def _play(first_move: int):
    """The first moves of a legal game; another first_move gives another game."""
    initial = state = create_initial_state(BoardType.SQUARE8, num_players=2)
    moves = []
    for _ in range(8):
        legal = GameEngine.get_valid_moves(state, state.current_player)
        if legal:
            move = legal[0 if moves else first_move]
        else:
            requirement = GameEngine.get_phase_requirement(state, state.current_player)
            move = GameEngine.synthesize_bookkeeping_move(requirement, state)
        moves.append(move)
        state = GameEngine.apply_move(state, move)
    return initial, state, moves


def _make_db(path, game_ids):
    db = GameReplayDB(str(path))
    for number, game_id in enumerate(game_ids):
        initial, final, moves = _play(number)
        db.store_game(
            game_id=game_id,
            initial_state=initial,
            final_state=final,
            moves=moves,
            metadata={"source": "test"},
            store_history_entries=False,
        )
    db.close()
    return path


def _run_sql(path, sql, *args):
    with closing(sqlite3.connect(path)) as conn, conn:
        return conn.execute(sql, args).fetchall()


def _game_ids(path):
    return sorted(row[0] for row in _run_sql(path, "SELECT game_id FROM games"))


def _move_to_inline(path, game_id):
    moves = _run_sql(path, "SELECT move_json FROM game_moves WHERE game_id = ? ORDER BY move_number", game_id)
    _run_sql(path, "ALTER TABLE games ADD COLUMN moves TEXT")
    payload = json.dumps([json.loads(move) for (move,) in moves])
    _run_sql(path, "UPDATE games SET game_status = 'completed'")
    _run_sql(path, "UPDATE games SET moves = ? WHERE game_id = ?", payload, game_id)
    _run_sql(path, "DELETE FROM game_moves WHERE game_id = ?", game_id)


@pytest.fixture
def inline_db(tmp_path):
    """An older, readable recording with no normalized move rows."""
    path = _make_db(tmp_path / "experimental_inline #1.db", ["old"])
    _move_to_inline(path, "old")
    _run_sql(path, "DROP TABLE game_moves")
    _run_sql(path, "UPDATE schema_metadata SET value = '17' WHERE key = 'schema_version'")
    return path


def test_merge_rejects_inline_before_copying_any_source(tmp_path, inline_db, monkeypatch, capsys):
    good = _make_db(tmp_path / "experimental_good.db", ["new"])
    output = tmp_path / "experimental_merged.db"
    monkeypatch.setattr(
        sys, "argv", ["merge", "--db", str(good), "--db", str(inline_db), "--output", str(output)]
    )
    with pytest.raises(SystemExit) as refused:
        merge_game_dbs.main()
    assert refused.value.code == 2
    assert "game_moves" in capsys.readouterr().err
    assert not output.exists()
    assert _run_sql(inline_db, "SELECT value FROM schema_metadata WHERE key = 'schema_version'") == [("17",)]


def test_inline_cannot_be_copied_through_direct_merge(tmp_path, inline_db):
    with GameReplayDB(str(tmp_path / "experimental_destination.db")) as dest:
        with pytest.raises(ValueError, match="game_moves"):
            merge_game_dbs._merge_single_db(dest, str(inline_db), store_history_entries=False, compress_states=False)
        assert dest.get_game_metadata("old") is None


@pytest.mark.parametrize("placeholder", [False, True])
def test_distillation_does_not_count_inline_positions(inline_db, placeholder):
    from scripts import distill_to_nnue

    if placeholder:
        # An unrecognized table would make the replay reader fall back to games.moves.
        _run_sql(inline_db, "CREATE TABLE game_moves (game_id TEXT, move_number INTEGER)")
    with pytest.raises(ValueError, match="game_moves"):
        distill_to_nnue.count_available_positions([str(inline_db)], BoardType.SQUARE8)


@pytest.mark.parametrize("allow_unchecked", [False, True])
def test_distillation_refuses_inline_even_when_skipping_replay_checks(inline_db, monkeypatch, allow_unchecked):
    from scripts import distill_to_nnue as distill

    monkeypatch.setattr(distill, "game_problem", lambda *_: None)
    monkeypatch.setattr(distill.DistillationDataset, "_sample_from_game", lambda *args: iter(["sample"]))
    dataset = distill.DistillationDataset(
        [str(inline_db)], None, distill.DistillationConfig(min_game_length=5), allow_unchecked_games=allow_unchecked
    )
    with pytest.raises(ValueError, match="game_moves"):
        list(dataset)


def test_distillation_dry_run_rejects_inline_before_loading_models(inline_db, monkeypatch, capsys):
    from scripts import distill_to_nnue

    args = ["distill", "--nn-model", "unused", "--db", str(inline_db), "--output", "unused"]
    monkeypatch.setattr(sys, "argv", [*args, "--dry-run", "--allow-noncanonical", "--device", "cpu"])
    with pytest.raises(SystemExit) as refused:
        distill_to_nnue.main()
    assert refused.value.code == 2
    assert "game_moves" in capsys.readouterr().err
    assert _run_sql(inline_db, "SELECT value FROM schema_metadata WHERE key = 'schema_version'") == [("17",)]


@pytest.mark.parametrize("normalized", [[], ["good"]])
def test_mixed_layout_only_uses_games_with_normalized_rows(tmp_path, monkeypatch, normalized, capsys):
    from scripts import distill_to_nnue as distill

    source = _make_db(tmp_path / "experimental_mixed.db", ["old", *normalized])
    _move_to_inline(source, "old")
    _run_sql(source, "UPDATE games SET moves = 'broken' WHERE game_id = 'good'")
    paths = [str(source)]
    available = distill.count_available_positions(paths, BoardType.SQUARE8)
    monkeypatch.setattr(
        distill.DistillationDataset, "_sample_from_game", lambda self, db, game_id, *_: iter([game_id])
    )
    config = distill.DistillationConfig(min_game_length=5)
    sampled = list(distill.DistillationDataset(paths, None, config, allow_unchecked_games=True))
    output = tmp_path / "experimental_merged.db"
    with GameReplayDB(str(output)) as dest:
        merge_game_dbs._merge_single_db(dest, str(source), store_history_entries=False, compress_states=False)
    assert (available, sampled, _game_ids(output)) == (8 * len(normalized), normalized, normalized)
    assert "Skipped 1 game(s) with inline moves only" in capsys.readouterr().err


def test_reanalysis_rejects_inline_before_loading_an_encoder(inline_db, tmp_path, monkeypatch):
    from scripts import reanalyze_replay_dataset as reanalysis

    output = tmp_path / "experimental_unused.npz"
    monkeypatch.setattr(reanalysis, "_build_encoder", lambda *a, **kw: pytest.fail("started the encoder"))
    with pytest.raises(ValueError, match="game_moves"):
        reanalysis.reanalyze_replay_dataset(str(inline_db), BoardType.SQUARE8, 2, str(output))
    assert not output.exists()
    assert _run_sql(inline_db, "SELECT value FROM schema_metadata WHERE key = 'schema_version'") == [("17",)]


def test_reanalysis_reads_only_normalized_games_in_mixed_sources(tmp_path, monkeypatch):
    from scripts import reanalyze_replay_dataset as reanalysis

    source = _make_db(tmp_path / "experimental_reanalysis.db", ["old", "normalized"])
    _move_to_inline(source, "old")
    output = tmp_path / "experimental_unused.npz"
    seen = []
    # Stop before any policy search, feature generation or training data write.
    monkeypatch.setattr(reanalysis, "_build_encoder", lambda *a, **kw: None)
    monkeypatch.setattr(GameReplayDB, "get_state_at_move", lambda self, game_id, _: seen.append(game_id))
    reanalysis.reanalyze_replay_dataset(str(source), BoardType.SQUARE8, 2, str(output))
    assert seen == ["normalized"]
    assert not output.exists()


@pytest.mark.parametrize("exclude", [False, True])
def test_reanalysis_recovery_filter_uses_recorded_move_types(tmp_path, monkeypatch, exclude):
    from scripts import reanalyze_replay_dataset as reanalysis

    source = _make_db(tmp_path / "experimental_recovery.db", ["normal", "slide", "skip"])
    # Test selection on decoded moves, not the legality of these synthetic endings.
    for game_id, kind in [("slide", "recovery_slide"), ("skip", "skip_recovery")]:
        number, raw = _run_sql(
            source,
            "SELECT move_number, move_json FROM game_moves WHERE game_id = ? ORDER BY move_number DESC LIMIT 1",
            game_id,
        )[0]
        _run_sql(
            source,
            "UPDATE game_moves SET move_type = ?, move_json = ? WHERE game_id = ? AND move_number = ?",
            kind,
            json.dumps({**json.loads(raw), "type": kind}),
            game_id,
            number,
        )

    # Stop at the first state lookup, before replaying or encoding anything.
    seen = []
    monkeypatch.setattr(reanalysis, "_build_encoder", lambda *a, **kw: None)
    monkeypatch.setattr(GameReplayDB, "get_state_at_move", lambda self, game_id, _: seen.append(game_id))
    output = tmp_path / "experimental_unused.npz"
    args = ["reanalyze", "--db", str(source), "--board-type", "square8", "--num-players", "2", "--output", str(output)]
    if exclude:
        args.append("--exclude-recovery")
    monkeypatch.setattr(sys, "argv", args)
    reanalysis.main()
    assert sorted(seen) == (["normal"] if exclude else ["normal", "skip", "slide"])
    assert not output.exists()


def _break_first_placement(path, game_id):
    """Take away the position of a ring placement, the damage that the cleanup looks for."""
    move_number, move_json = _run_sql(
        path,
        "SELECT move_number, move_json FROM game_moves WHERE game_id = ? AND move_type = 'place_ring'",
        game_id,
    )[0]
    _run_sql(
        path,
        "UPDATE game_moves SET move_json = ? WHERE game_id = ? AND move_number = ?",
        json.dumps({**json.loads(move_json), "to": None}),
        game_id,
        move_number,
    )


@pytest.fixture
def damaged_db(tmp_path):
    path = _make_db(tmp_path / "games.db", ["good", "bad"])
    _break_first_placement(path, "bad")
    return path


@pytest.fixture
def reads_everything(monkeypatch):
    """Fail if a script reads games with iterate_games()'s own limit of 10,000."""
    original = GameReplayDB.iterate_games

    def iterate_games(self, *args, **kwargs):
        assert kwargs.get("limit") == sys.maxsize
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GameReplayDB, "iterate_games", iterate_games)


class TestMerge:
    def _merge(self, monkeypatch, output, *sources):
        args = [arg for source in sources for arg in ("--db", str(source))]
        monkeypatch.setattr(sys, "argv", ["merge", "--output", str(output), "--dedupe-by-game-id", *args])
        merge_game_dbs.main()

    def test_good_copy_is_merged_after_a_broken_one(self, tmp_path, monkeypatch, reads_everything):
        broken = _make_db(tmp_path / "broken.db", ["game"])
        _run_sql(broken, "DELETE FROM game_moves WHERE move_number > 0")
        good = _make_db(tmp_path / "good.db", ["game", "other"])
        _run_sql(good, "UPDATE games SET metadata_json = '[1]' WHERE game_id = 'other'")

        self._merge(monkeypatch, tmp_path / "out.db", broken, good)

        assert _game_ids(tmp_path / "out.db") == ["game", "other"]
        assert _run_sql(tmp_path / "out.db", "SELECT COUNT(*) FROM game_moves") == [(16,)]

    def test_outputs_in_one_folder_do_not_share_their_progress(self, tmp_path):
        first, second = str(tmp_path / "a.db"), str(tmp_path / "b.db")
        merge_game_dbs._save_merge_state(first, {"processed_dbs": ["x.db"], "seen_game_ids": []})

        assert merge_game_dbs._load_merge_state(first)["processed_dbs"] == ["x.db"]
        assert merge_game_dbs._load_merge_state(second)["processed_dbs"] == []


class TestCleanup:
    def test_export_writes_the_valid_games(self, damaged_db, tmp_path, reads_everything):
        output = _make_db(tmp_path / "out.db", ["old"])

        assert cleanup_corrupt_games.export_valid_games(str(damaged_db), str(output)) == 1

        assert _game_ids(output) == ["good"]
        assert _game_ids(damaged_db) == ["bad", "good"]
        db = GameReplayDB(str(output))
        [(_, _, moves)] = db.iterate_games(limit=sys.maxsize)
        db.close()
        assert [(m.type, m.to) for m in moves] == [(m.type, m.to) for m in _play(0)[2]]
        assert sorted(p.name for p in tmp_path.iterdir() if ".tmp" in p.name) == []

    def test_export_onto_the_source_is_refused(self, damaged_db, tmp_path):
        link = tmp_path / "link.db"
        link.symlink_to(damaged_db)
        for output in (damaged_db, link):
            with pytest.raises(ValueError, match="another file"):
                cleanup_corrupt_games.export_valid_games(str(damaged_db), str(output))
        assert _game_ids(damaged_db) == ["bad", "good"]

    @pytest.mark.parametrize("problem", ["nothing valid", "no source", "crash"])
    def test_failed_export_leaves_the_old_output(self, damaged_db, tmp_path, monkeypatch, problem):
        output = _make_db(tmp_path / "out.db", ["old"])
        source = damaged_db
        if problem == "nothing valid":
            _break_first_placement(source, "good")
            assert cleanup_corrupt_games.export_valid_games(str(source), str(output)) == 0
        elif problem == "no source":
            source = tmp_path / "missing.db"
            with pytest.raises(FileNotFoundError):
                cleanup_corrupt_games.export_valid_games(str(source), str(output))
            assert not source.exists()
        else:
            monkeypatch.setattr(cleanup_corrupt_games, "is_move_corrupted", lambda move: 1 / 0)
            with pytest.raises(ZeroDivisionError):
                cleanup_corrupt_games.export_valid_games(str(source), str(output))

        assert _game_ids(output) == ["old"]
        assert [p.name for p in tmp_path.iterdir() if ".tmp" in p.name] == []

    def test_delete_removes_only_the_corrupt_game(self, damaged_db, reads_everything):
        assert cleanup_corrupt_games.delete_corrupt_games(str(damaged_db), dry_run=True) == 1
        assert _game_ids(damaged_db) == ["bad", "good"]

        assert cleanup_corrupt_games.delete_corrupt_games(str(damaged_db), dry_run=False) == 1
        assert _game_ids(damaged_db) == ["good"]
        assert _run_sql(damaged_db, "SELECT DISTINCT game_id FROM game_moves") == [("good",)]

    def test_failed_delete_is_an_error_and_deletes_nothing(self, damaged_db):
        _run_sql(
            damaged_db,
            "CREATE TRIGGER no_delete BEFORE DELETE ON game_players BEGIN SELECT RAISE(ABORT, 'no'); END",
        )
        with pytest.raises(sqlite3.Error):
            cleanup_corrupt_games.delete_corrupt_games(str(damaged_db), dry_run=False)
        assert _run_sql(damaged_db, "SELECT COUNT(*) FROM game_moves WHERE game_id = 'bad'") == [(8,)]

    def test_unreadable_database_is_not_reported_as_clean(self, damaged_db, tmp_path):
        folder = tmp_path / "unreadable"
        folder.mkdir()
        (folder / "broken.db").write_text("not a database")

        assert cluster_cleanup_corrupt_data.run_cleanup_local(str(folder / "broken.db")).error
        assert not cluster_cleanup_corrupt_data.verify_cleanup([{"path": str(folder), "description": "x"}])
        result = cluster_cleanup_corrupt_data.run_cleanup_local(str(damaged_db), confirm=True)
        assert (result.error, result.corrupt_games, result.valid_games) == (None, 1, 1)
        assert _game_ids(damaged_db) == ["good"]


class TestAggregate:
    @pytest.fixture
    def nodes(self, tmp_path):
        folder = tmp_path / "nodes"
        folder.mkdir()
        path = _make_db(folder / "node.db", ["won", "drawn", "excluded", "damaged"])
        _run_sql(path, "ALTER TABLE games ADD COLUMN excluded_from_training INTEGER DEFAULT 0")
        # chunked_jsonl_converter.py stores winner 0 when nobody won
        _run_sql(path, "UPDATE games SET game_status = 'completed', winner = (game_id = 'won')")
        _run_sql(path, "UPDATE games SET excluded_from_training = 1 WHERE game_id = 'excluded'")
        _run_sql(path, "UPDATE games SET winner = 7 WHERE game_id = 'damaged'")
        return folder

    def _aggregate(self, monkeypatch, nodes, output, *args):
        argv = ["aggregate", "--input-dir", str(nodes), "--output", str(output), *args]
        monkeypatch.setattr(sys, "argv", argv)
        aggregate_cluster_dbs.main()
        return sorted(row[0] for row in _run_sql(output, "SELECT original_id FROM games"))

    def test_keeps_draws_and_leaves_excluded_games_out(self, nodes, tmp_path, monkeypatch):
        output = tmp_path / "out.db"
        assert self._aggregate(monkeypatch, nodes, output) == ["drawn", "won"]
        assert _run_sql(output, "SELECT DISTINCT total_moves FROM games") == [(8,)]
        assert self._aggregate(monkeypatch, nodes, output, "--include-excluded") == ["drawn", "excluded", "won"]
        assert [_run_sql(p, "SELECT COUNT(*) FROM games") for p in tmp_path.glob("out.backup_*")] == [[(2,)]]

    def test_games_can_be_replayed_from_the_output(self, nodes, tmp_path, monkeypatch):
        """Also after another round, and from an output of the version that wrote state_json."""
        first, second, third = tmp_path / "1" / "out.db", tmp_path / "2" / "out.db", tmp_path / "3.db"
        self._aggregate(monkeypatch, nodes, first)
        assert self._starting_positions(first) == [(True, 8)] * 2
        self._aggregate(monkeypatch, first.parent, second)
        assert self._starting_positions(second) == [(True, 8)] * 2
        _run_sql(second, "ALTER TABLE game_initial_state RENAME COLUMN initial_state_json TO state_json")
        _run_sql(second, "ALTER TABLE game_initial_state DROP COLUMN compressed")
        self._aggregate(monkeypatch, second.parent, third)
        assert self._starting_positions(third) == [(True, 8)] * 2

    @staticmethod
    def _starting_positions(path):
        db = GameReplayDB(str(path))
        start = create_initial_state(BoardType.SQUARE8, num_players=2)
        games = [(state.board.stacks == start.board.stacks, len(moves)) for _, state, moves in db.iterate_games()]
        db.close()
        return games

    def test_failure_leaves_the_old_output(self, nodes, tmp_path, monkeypatch):
        output = tmp_path / "out.db"
        self._aggregate(monkeypatch, nodes, output)
        monkeypatch.setattr(aggregate_cluster_dbs, "aggregate_database", lambda *a, **k: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            self._aggregate(monkeypatch, nodes, output)
        assert _run_sql(output, "SELECT COUNT(*) FROM games") == [(2,)]
        assert sorted(p.name for p in tmp_path.iterdir()) == ["nodes", "out.db"]
