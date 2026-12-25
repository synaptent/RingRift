"""What a training file (NPZ) says about itself, so that it trains only a network it fits."""

from __future__ import annotations

import zipfile
import zlib
from pathlib import Path
from typing import NamedTuple

# What run_nn_training_baseline.py can train
TRAINABLE_BOARDS = ("square8", "square19", "hexagonal")
TRAINABLE_PLAYERS = (2, 3, 4)
TRAINABLE_FEATURE_VERSION = 2  # TrainConfig.feature_version; the script has no option for it
TRAINABLE_MODEL_VERSIONS = ("v3", "v2")  # The first one whose input fits is trained


class TrainingFileKind(NamedTuple):
    """Files of the same kind can train the same network."""

    board: str
    players: int
    model_version: str

    def __str__(self) -> str:
        return f"{self.board}_{self.players}p for a {self.model_version} network"


def read_training_file_kind(path: Path) -> TrainingFileKind:
    """Read the board, the number of players and the input version that the file names.

    Raises:
        ValueError: The file doesn't name one of them, mixes games with different numbers of
            players, can't be read, may hold games that didn't pass the replay check, or the
            training would refuse it for another reason. The text says which.
    """
    import numpy as np

    from app.models import BoardType
    from app.training.board_encoding_contract import get_expected_channels
    from app.training.checked_games import file_problem
    from app.training.training_exclusions import TrainingExclusion, check_training_input

    try:
        check_training_input(path)  # The training's own check: analysis-only files, evaluation games
        # Only these small entries are read, not the positions
        with np.load(path, allow_pickle=False) as data:
            old_moves = "policy_encoding" in data.files and str(data["policy_encoding"]) == "legacy_max_n"
            named = {
                name: np.unique(data[name]).tolist() if name in data.files else []
                for name in ("board_type", "num_players", "feature_version", "in_channels")
            }
    except TrainingExclusion:
        raise
    except (OSError, ValueError, TypeError, EOFError, KeyError, zipfile.BadZipFile, zlib.error) as e:
        raise ValueError(f"it can't be read ({e})") from e
    if problem := file_problem(path):
        raise ValueError(problem)

    for name, values in named.items():
        if len(values) != 1:
            raise ValueError(f"it names no {name}" if not values else f"it mixes several {name}: {values}")
    board, players, feature_version, channels = (values[0] for values in named.values())

    board = str(board).lower()  # One exporter writes SQUARE8, the other square8
    if board not in TRAINABLE_BOARDS or players not in TRAINABLE_PLAYERS:
        raise ValueError(f"the training script can't train {board} with {players} players")
    if feature_version != TRAINABLE_FEATURE_VERSION:
        raise ValueError(
            f"it has input version {feature_version}, and the training script needs {TRAINABLE_FEATURE_VERSION}"
        )
    if old_moves:
        raise ValueError("it numbers the moves in the old way (legacy_max_n), which the training refuses")
    for model_version in TRAINABLE_MODEL_VERSIONS:
        if channels == get_expected_channels(BoardType(board), model_version):
            return TrainingFileKind(board, int(players), model_version)
    raise ValueError(f"its input has {channels} channels, which fits no network for {board}")
