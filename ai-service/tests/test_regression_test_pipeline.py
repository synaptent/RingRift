"""The smoke test must never train on a partial quick fixture."""

import json
import subprocess
import sys

import numpy as np
import pytest


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    # The script normally sets this at import. Keep it local to these tests.
    monkeypatch.setenv("RINGRIFT_DISABLE_TORCH_COMPILE", "1")
    from scripts import regression_test_pipeline

    monkeypatch.setattr(regression_test_pipeline, "PROJECT_ROOT", tmp_path)
    return regression_test_pipeline


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("late_error", [False, True])
def test_partial_quick_fixture_is_never_published(pipeline, tmp_path, monkeypatch, existing, late_error):
    final = tmp_path / "quick_test.jsonl"
    if existing:
        final.write_bytes(b"prior fixture\n")

    def write_prefix(path):
        with path.open("w") as output:
            for index in range(pipeline.QUICK_FIXTURE_GAMES - 1):
                output.write(json.dumps({"game_id": index}) + "\n")
        if late_error:
            raise OSError("last game failed")

    monkeypatch.setattr(pipeline, "_write_quick_fixture_jsonl", write_prefix)
    with pytest.raises(
        OSError if late_error else RuntimeError,
        match="last game failed" if late_error else "Generated 7 games, expected 8",
    ):
        pipeline._find_or_create_quick_jsonl(tmp_path)

    assert list(tmp_path.iterdir()) == ([final] if existing else [])
    if existing:
        assert final.read_bytes() == b"prior fixture\n"


@pytest.mark.parametrize("source", ["tests/fixtures/selfplay_hex8_2p.jsonl", "data/selfplay/regression_test.jsonl"])
def test_explicit_quick_fixture_keeps_its_own_game_count(pipeline, tmp_path, monkeypatch, source):
    fixture = tmp_path / source
    fixture.parent.mkdir(parents=True)
    fixture.write_text(json.dumps({"game_id": "a" * 1024}) + "\n")
    monkeypatch.setattr(pipeline, "_write_quick_fixture_jsonl", lambda path: pytest.fail("generated"))

    result = pipeline._find_or_create_quick_jsonl(tmp_path)

    assert result == tmp_path / fixture.name
    assert result.read_bytes() == fixture.read_bytes()


def test_complete_quick_fixture_is_published(pipeline, tmp_path, monkeypatch):
    final = tmp_path / "quick_test.jsonl"
    content = "".join(json.dumps({"game_id": n}) + "\n" for n in range(pipeline.QUICK_FIXTURE_GAMES))

    def generate(path):
        path.write_text(content)
        assert not final.exists()

    monkeypatch.setattr(pipeline, "_write_quick_fixture_jsonl", generate)
    assert pipeline._find_or_create_quick_jsonl(tmp_path) == final
    assert final.read_text() == content
    assert list(tmp_path.iterdir()) == [final]


def test_short_export_stops_before_training(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "_canonical_model_available", lambda: False)
    monkeypatch.setattr(pipeline, "results", [])
    monkeypatch.setattr(sys, "argv", ["regression_test_pipeline.py", "--quick"])

    def generate(path):
        game = {"moves": [{}] * 8 + [{"policy_target": False}]}
        path.write_text((json.dumps(game) + "\n") * pipeline.QUICK_FIXTURE_GAMES)

    def export(cmd, **kwargs):
        output = cmd[cmd.index("--output") + 1]
        np.savez(output, features=np.zeros((63, 40, 9, 9), dtype=np.float32))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(pipeline, "_write_quick_fixture_jsonl", generate)
    monkeypatch.setattr(pipeline.subprocess, "run", export)
    monkeypatch.setattr(pipeline, "test_training", lambda *args: pytest.fail("trained on a short batch"))
    with pytest.raises(SystemExit) as exc:
        pipeline.main()
    assert exc.value.code == 1
    assert pipeline.results[-1].error == "Quick fixture exported 63 of 64 decisions"


def test_quick_fixture_passes_the_replay_check(pipeline, tmp_path, monkeypatch):
    """Otherwise the export leaves the games out, and training refuses the file."""
    from scripts.jsonl_to_npz import _game_problem

    monkeypatch.setattr(pipeline, "QUICK_FIXTURE_GAMES", 2)
    pipeline._write_quick_fixture_jsonl(tmp_path / "games.jsonl")
    games = [json.loads(line) for line in (tmp_path / "games.jsonl").read_text().splitlines()]
    assert [_game_problem(game) for game in games] == [None, None]
