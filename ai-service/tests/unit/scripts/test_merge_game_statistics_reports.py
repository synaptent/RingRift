"""Merging a directory should count each analyzer report once, even on a rerun."""

import json
import os
from pathlib import Path

import pytest

from scripts.merge_game_statistics_reports import main


def _report(path: Path) -> None:
    summary = {"total_games": 3, "total_moves": 27, "data_sources": 1}
    config = {"board_type": "hex8", "num_players": 2, **summary, "wins_by_player": {"1": 2, "2": 1}}
    path.write_text(json.dumps({"summary": summary, "configurations": {"hex8_2p": config}}), encoding="utf-8")


@pytest.mark.parametrize("kind", ["json", "both"])
def test_rerunning_in_the_input_directory_counts_only_sources(tmp_path, kind):
    source = tmp_path / "host.json"
    _report(source)
    destination = tmp_path / ("combined.json" if kind == "json" else "combined")
    for _ in range(2):
        assert main(["--inputs", str(tmp_path), "--output", str(destination), "--format", kind, "--strict"]) == 0
        result = json.loads((tmp_path / "combined.json").read_text(encoding="utf-8"))
        assert result["summary"] == {"total_games": 3, "total_moves": 27, "data_sources": 1}
        assert result["configurations"]["hex8_2p"]["wins_by_player"] == {"1": 2, "2": 1}
        assert [row["path"] for row in result["inputs"]] == [str(source)]
        if kind == "both":
            assert "**Total Games:** 3" in (tmp_path / "combined.md").read_text(encoding="utf-8")


def test_aliases_count_once_but_equal_reports_from_distinct_hosts_count_twice(tmp_path, capsys):
    first = tmp_path / "one.json"
    second = tmp_path / "two.json"
    _report(first)
    _report(second)
    os.link(first, tmp_path / "alias.json")
    (tmp_path / "link.json").symlink_to(second)
    assert main(["--inputs", str(first), str(second), str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["summary"]["total_games"] == 6
    assert [row["path"] for row in report["inputs"]] == [str(first), str(second)]


@pytest.mark.parametrize("kind", ["json", "both", "markdown"])
def test_output_alias_cannot_replace_an_input(tmp_path, kind):
    source = tmp_path / "original.json"
    _report(source)
    before = source.read_bytes()
    alias = tmp_path / "other.json"
    alias.symlink_to(source)
    assert main(["--inputs", str(source), "-o", str(alias), "--format", kind]) == 1
    assert source.read_bytes() == before
    assert not (tmp_path / "other.md").exists()


def test_only_prior_output_left_keeps_the_last_result(tmp_path):
    source = tmp_path / "one.json"
    _report(source)
    output = tmp_path / "combined.json"
    assert main(["--inputs", str(tmp_path), "-o", str(output)]) == 0
    previous = output.read_bytes()
    source.rename(tmp_path / "one.archived")
    assert main(["--inputs", str(tmp_path), "-o", str(output)]) == 1
    assert output.read_bytes() == previous

def test_both_outputs_cannot_target_one_file(tmp_path):
    source = tmp_path / "one.json"
    _report(source)
    previous = tmp_path / "combined.json"
    previous.write_text("earlier result", encoding="utf-8")
    os.link(previous, tmp_path / "combined.md")
    assert main(["--inputs", str(source), "-o", str(previous), "--format", "both"]) == 1
    assert previous.read_text(encoding="utf-8") == "earlier result"


def test_missing_file_keeps_strict_and_skip_behaviour(tmp_path, capsys):
    source = tmp_path / "host.json"
    _report(source)
    args = ["--inputs", str(tmp_path / "missing.json"), str(source)]
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert len(report["merge_warnings"]) == 1
    assert report["summary"]["total_games"] == 3
    with pytest.raises(FileNotFoundError):
        main([*args, "--strict"])

def test_separate_combined_report_is_still_an_input(tmp_path):
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    _report(first)
    _report(second)
    prior = tmp_path / "region.json"
    assert main(["--inputs", str(first), "-o", str(prior)]) == 0
    target = tmp_path / "combined.json"
    assert main(["--inputs", str(prior), str(second), "-o", str(target)]) == 0
    assert json.loads(target.read_text(encoding="utf-8"))["summary"]["total_games"] == 6
    target.rename(tmp_path / "elsewhere.json")
    os.link(prior, target)
    previous = prior.read_bytes()
    assert main(["--inputs", str(prior), str(second), "-o", str(target)]) == 1
    assert prior.read_bytes() == previous
