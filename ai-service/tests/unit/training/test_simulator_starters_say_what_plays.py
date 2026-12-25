"""What the curriculum and start_cluster.sh ask the GPU simulator to play.

Nothing is started: only the commands are read.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path
from unittest.mock import patch

import pytest

from app.models import BoardType
from app.training.curriculum import CurriculumConfig, CurriculumTrainer
from app.training.selfplay_config import create_argument_parser
from app.training.train_cli import parse_args

START_CLUSTER = Path(__file__).resolve().parents[3] / "scripts" / "start_cluster.sh"


def _parse(words: list[str]):
    return create_argument_parser("test", include_gpu=True).parse_known_args(words)[0]


@pytest.mark.parametrize(
    "asked, mode, evaluates",
    [
        ({}, "heuristic-only", True),
        ({"engine": "heuristic"}, "heuristic-only", True),
        ({"engine": "random"}, "random", False),
    ],
)
def test_the_curriculum_names_what_plays_and_gets_its_database(tmp_path, asked, mode, evaluates):
    config = CurriculumConfig(
        board_type=BoardType.HEX8, num_players=3, games_per_generation=7, output_dir=str(tmp_path), **asked
    )
    trainer = CurriculumTrainer(config)
    with patch("subprocess.run") as run:
        database = trainer._generate_selfplay(0)
    words = run.call_args.args[0]
    assert words[:2] == ["python", "scripts/store_run_gpu_selfplay.py"]
    assert ("--use-heuristic" in words) is evaluates

    options = _parse(words[2:])
    assert (options.engine_mode, options.board, options.num_players, options.num_games) == (mode, "hex8", 3, 7)
    # The program stores the games in games.db in this folder
    assert Path(options.output_dir) / "games.db" == database


@pytest.mark.parametrize(
    "asked, named",
    [
        ({"engine": "descent"}, "descent"),
        ({"engine": "mcts"}, "mcts"),
        ({"engine_mix": "per_game"}, "per_game"),
    ],
)
def test_the_curriculum_refuses_what_the_simulator_cannot_play(tmp_path, asked, named):
    with pytest.raises(ValueError, match=named):
        CurriculumTrainer(CurriculumConfig(output_dir=str(tmp_path / "runs"), **asked))
    assert not (tmp_path / "runs").exists()


def test_the_command_line_asks_for_the_heuristic_by_default(tmp_path):
    args = parse_args(["--curriculum"])
    CurriculumTrainer(
        CurriculumConfig(
            engine=args.curriculum_engine, engine_mix=args.curriculum_engine_mix, output_dir=str(tmp_path)
        )
    )
    assert args.curriculum_engine == "heuristic"
    with pytest.raises(SystemExit):
        parse_args(["--curriculum", "--curriculum-engine", "descent"])


def test_start_cluster_starts_the_heuristic_by_its_name():
    script = START_CLUSTER.read_text()
    engine = shlex.split(re.search(r'^SELFPLAY_ENGINE="(.*)"$', script, re.MULTILINE).group(1))
    assert _parse(engine).engine_mode == "heuristic-only"
    assert "--use-heuristic" in engine

    starts = [line for line in script.splitlines() if "run_gpu_selfplay.py --board" in line]
    assert len(starts) == 2  # The dry run's message and the real start
    assert all("$SELFPLAY_ENGINE" in line and "--engine-mode" not in line for line in starts)
