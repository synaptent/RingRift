"""What auto_promote.py promotes: a named model only after evaluating it, a rated one only by its exact name."""

import sys
from unittest.mock import AsyncMock, patch

import pytest

import scripts.auto_promote as auto_promote
from app.coordination.pipeline_actions import ActionConfig, trigger_promotion


@pytest.fixture
def promotions(monkeypatch):
    """Record what would be promoted, and promote nothing."""
    calls = []
    monkeypatch.setattr(auto_promote, "get_production_candidates", lambda *a, **k: ["a rated model"])
    monkeypatch.setattr(auto_promote, "run_promotion", lambda *a, **k: calls.append("by rating") or [])
    monkeypatch.setattr(
        auto_promote, "run_gauntlet_promotion", lambda **k: calls.append(str(k["model_path"])) or True
    )
    monkeypatch.setattr(auto_promote, "HAS_PROCESS_UTILS", False)
    return calls


def _run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["auto_promote.py", *args])
    auto_promote.main()


@pytest.mark.parametrize("more", [[], ["--daemon"], ["--dry-run"], ["--sync-to-cluster"]])
def test_a_named_model_without_gauntlet_is_refused(promotions, monkeypatch, capsys, tmp_path, more):
    database = tmp_path / "ratings.db"
    database.touch()

    with pytest.raises(SystemExit) as stopped:
        _run(monkeypatch, "--model", "models/mine.pth", "--db", str(database), *more)

    assert stopped.value.code == 2
    assert "--model requires --gauntlet" in capsys.readouterr().err
    assert promotions == []


def test_a_named_model_with_gauntlet_is_evaluated(promotions, monkeypatch):
    with pytest.raises(SystemExit) as stopped:
        _run(monkeypatch, "--gauntlet", "--model", "models/mine.pth", "--board-type", "hex8", "--num-players", "2")

    assert stopped.value.code == 0
    assert promotions == ["models/mine.pth"]


@pytest.mark.parametrize(
    "option",
    [
        ["--board-type", "hex8"],
        ["--num-players", "2"],
        ["--games", "0"],
        ["--model-type", "cnn"],
        ["--sync-to-cluster"],
        ["--skip-resource-check"],
        ["--max-retries", "3"],
    ],
)
def test_options_of_the_evaluation_are_refused_without_gauntlet(promotions, monkeypatch, capsys, tmp_path, option):
    database = tmp_path / "ratings.db"
    database.touch()

    with pytest.raises(SystemExit) as stopped:
        _run(monkeypatch, "--db", str(database), *option)

    assert stopped.value.code == 2
    assert f"{option[0]} only work with --gauntlet" in capsys.readouterr().err
    assert promotions == []


@pytest.fixture
def models(monkeypatch, tmp_path):
    """Model files in a temporary folder, each containing its own path."""

    def make(*paths):
        for path in paths:
            file = tmp_path / "models" / path
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(path)

    monkeypatch.setattr(auto_promote, "AI_SERVICE_ROOT", tmp_path)
    monkeypatch.setattr(auto_promote, "PRODUCTION_DIR", tmp_path / "models" / "production")
    return make


def test_the_file_with_the_rated_name_is_promoted(models, tmp_path):
    models("best_hex8_2p.pt", "archive/best_hex8_2p_old.pt", "nnue/my_best_hex8_2p.pt")

    assert auto_promote.promote_model("best_hex8_2p", 1700.0)

    latest = tmp_path / "models" / "production" / "hex8_2p" / "latest.pt"
    assert latest.read_text() == "best_hex8_2p.pt"


def test_a_file_with_a_similar_name_is_not_promoted(models, tmp_path, capsys):
    models("best_hex8_2p_old.pt", "nnue_policy_best_hex8_2p.pt", "best_hex8_2p.pth")

    assert not auto_promote.promote_model("best_hex8_2p", 1700.0)

    assert "no file below models/ is named best_hex8_2p.pt" in capsys.readouterr().out
    assert not (tmp_path / "models" / "production").exists()


def test_nothing_is_promoted_if_several_files_have_the_rated_name(models, tmp_path, capsys):
    models("best_hex8_2p.pt", "archive/best_hex8_2p.pt")

    assert not auto_promote.promote_model("best_hex8_2p", 1700.0)

    message = capsys.readouterr().out
    assert "several files are named best_hex8_2p.pt" in message
    assert "archive/best_hex8_2p.pt" in message
    assert not (tmp_path / "models" / "production").exists()


def test_a_link_to_the_same_file_is_no_second_file(models, tmp_path):
    models("best_hex8_2p.pt", "nnue/other.pt")
    (tmp_path / "models" / "nnue" / "best_hex8_2p.pt").symlink_to(tmp_path / "models" / "best_hex8_2p.pt")

    assert auto_promote.promote_model("best_hex8_2p", 1700.0)


def test_promotion_by_rating_still_works(promotions, monkeypatch, tmp_path):
    database = tmp_path / "ratings.db"
    database.touch()

    _run(monkeypatch, "--db", str(database))

    assert promotions == ["by rating"]


@pytest.mark.asyncio
async def test_the_pipeline_reports_the_refusal(tmp_path):
    """Runs the script's real main(), in which nothing can be promoted."""
    script = tmp_path / "harmless_promotion.py"
    script.write_text(
        "import scripts.auto_promote as s\n"
        "s.get_production_candidates = s.run_promotion = lambda *a, **k: []\n"
        "s.run_gauntlet_promotion = lambda **k: False\n"
        "s.main()\n"
    )

    with patch("app.coordination.pipeline_actions._emit_promotion_complete", AsyncMock()) as promoted:
        result = await trigger_promotion(
            model_path="models/mine.pth",
            gauntlet_results={"win_rates": {"random": 100, "heuristic": 100}},
            board_type="hex8",
            num_players=2,
            config=ActionConfig(python_executable=sys.executable, promote_script=str(script)),
        )

    assert not result.success
    assert result.exit_code == 2
    assert "--model requires --gauntlet" in result.error
    assert result.metadata["promoted"] is False
    promoted.assert_not_called()
