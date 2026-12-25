"""The self-play engine modes that a queued job can start.

``JobManager.run_gpu_selfplay_job`` starts only these. Whatever picks an engine
mode for such a job must pick one of them: any other name is refused, because
no program plays what it promises.
"""

from __future__ import annotations

from pathlib import Path

_MODELS_DIR = Path(__file__).resolve().parents[2] / "models"

# generate_gumbel_selfplay.py
GUMBEL_MODES = frozenset({"gumbel-mcts", "gumbel-mcts-only", "gumbel", "gpu-gumbel"})
# selfplay.py --engine-mode mixed
MIXED_MODES = frozenset({"mixed", "mixed-opponents"})
# run_gpu_selfplay.py --engine-mode heuristic-only --use-heuristic
HEURISTIC_MODES = frozenset({"heuristic", "heuristic-only"})

STARTED_ENGINE_MODES = GUMBEL_MODES | MIXED_MODES | HEURISTIC_MODES

_NOT_CONNECTED = "the job manager does not start this player yet"
_OTHER_NAME = "it would start the player of another name; use '{}'"

_REASONS = {
    "multigame-gumbel": (
        "run_multigame_gumbel_selfplay.py plays on a simplified board, without the line, territory "
        "and further-capture steps. It may start again once it plays by the full rules"
    ),
    "mcts": _OTHER_NAME.format("gumbel-mcts"),
    "mcts-only": _OTHER_NAME.format("gumbel-mcts"),
    "diverse": _OTHER_NAME.format("mixed"),
    "gpu": "it names no player",
    "random": "random moves are no training data",
    "random-only": "random moves are no training data",
    "nnue-guided": "the simulator loads the NNUE network but does not use it to choose moves",
    **dict.fromkeys(
        (
            "minimax", "paranoid", "maxn", "brs", "descent", "descent-only", "policy-only",
            "nn-descent", "nn-minimax", "gnn", "hybrid", "gmo", "ebmo", "ig-gmo", "cage",
        ),
        _NOT_CONNECTED,
    ),
}


def engine_mode_refusal(engine_mode: str) -> str | None:
    """Why a queued job with this engine mode is not started, or None if it is."""
    if engine_mode in STARTED_ENGINE_MODES:
        return None
    reason = _REASONS.get(engine_mode, "unknown name")
    return f"engine mode '{engine_mode}' is refused: {reason}"


def missing_network(board_type: str, num_players: int) -> str | None:
    """Why a Gumbel job is not started on this computer, or None if it has a network file.

    A quick look at file names: no registry is opened and no other computer is asked.
    The program itself decides which file it uses, and whether that file fits.
    """
    board = {"hex": "hexagonal"}.get(board_type, board_type)
    short = {"square8": "sq8", "square19": "sq19"}.get(board, board)
    for name in {board, short}:
        if any(path.is_file() for path in _MODELS_DIR.glob(f"*{name}_{num_players}p*.pth")):
            return None

    # Imported here because it loads PyTorch. It looks for the checkpoints of training runs
    from app.training.selfplay_model_selector import SelfplayModelSelector

    selector = SelfplayModelSelector(board, num_players, search_cluster=False)
    if selector._get_canonical_model() or selector._get_latest_checkpoint():
        return None
    return f"no network for {board}_{num_players}p on this computer, and Gumbel search needs one"
