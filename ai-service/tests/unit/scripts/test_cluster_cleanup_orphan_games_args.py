"""Parse explicit argument lists only. Never run cleanup or discover targets."""

import pytest

from scripts.cluster_cleanup_orphan_games import build_parser


@pytest.mark.parametrize(
    "argv",
    [
        ["--dry-run", "--execute"],
        ["--execute", "--dry-run"],
        ["--execute", "--location", "local", "--dry-run"],
    ],
)
def test_preview_and_execution_conflict(argv, capsys):
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(argv)
    assert error.value.code == 2
    message = capsys.readouterr().err
    assert "--dry-run" in message and "--execute" in message


@pytest.mark.parametrize("flag", ["--e", "--exec", "--execut", "--dry", "--loc", "--verb"])
def test_options_cannot_be_abbreviated(flag, capsys):
    argv = [flag, "local"] if flag == "--loc" else [flag]
    with pytest.raises(SystemExit) as error:
        build_parser().parse_args(argv)
    assert error.value.code == 2
    assert flag in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "dry_run", "execute", "verbose"),
    [
        ([], False, False, False),
        (["--dry-run"], True, False, False),
        (["--execute"], False, True, False),
        (["-v"], False, False, True),
        (["--verbose"], False, False, True),
    ],
)
def test_default_is_non_executing_and_explicit_options_are_preserved(argv, dry_run, execute, verbose):
    assert vars(build_parser().parse_args(argv)) == {
        "dry_run": dry_run,
        "execute": execute,
        "location": "all",
        "verbose": verbose,
    }


@pytest.mark.parametrize("location", ["local", "cluster", "s3", "owc", "all"])
def test_explicit_execution_accepts_each_location(location):
    args = build_parser().parse_args(["--execute", "--location", location])
    assert vars(args) == {"dry_run": False, "execute": True, "location": location, "verbose": False}
