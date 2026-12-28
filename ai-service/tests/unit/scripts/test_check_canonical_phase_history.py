"""Input handling for the standalone phase-history checker."""

from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import check_canonical_phase_history as history


def test_missing_database_is_rejected_without_creating_it(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "missing" / "games.db"
    assert not db.parent.exists()

    # Exercise the real CLI path, including the database open if the check is skipped.
    try:
        status = history.main(["--db", str(db)])
    except SystemExit as exc:
        status = exc.code

    assert (status, db.parent.exists(), db.exists()) == (2, False, False)
    assert str(db) in capsys.readouterr().err


def test_directory_is_not_a_database(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        history.main(["--db", str(tmp_path)])
    assert exc.value.code == 2
    assert str(tmp_path) in capsys.readouterr().err


@pytest.mark.parametrize(
    ("options", "game_ids", "result"),
    [
        ([], None, 0),
        (["--game-id", "second", "--game-id", "first"], ["second", "first"], 1),
    ],
)
def test_existing_file_preserves_game_selection_and_result(
    tmp_path: Path, options: list[str], game_ids: list[str] | None, result: int
) -> None:
    db = tmp_path / "games.db"
    db.touch()
    with patch.object(history, "check_db", return_value=result) as check:
        assert history.main(["--db", str(db), *options]) == result
    check.assert_called_once_with(str(db), game_ids)
