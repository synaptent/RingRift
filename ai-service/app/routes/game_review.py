"""Internal, move-only review of finished two-player classic games."""

import logging
import threading
from pathlib import Path
from typing import Any, Literal

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from app.ai.inference_evidence import checked_values, observe_search
from app.ai.serving_checkpoint import checkpoint_digest, checkpoint_permitted
from app.models import AIConfig, BoardType, GameState, GameStatus, Move
from app.rules.history_contract import validate_canonical_move

logger = logging.getLogger(__name__)
router = APIRouter()
_MODELS = Path(__file__).resolve().parents[2] / "models"
_REVIEW_CACHE_LOCK = threading.Lock()
_REVIEW_NET_CACHE: dict[BoardType, tuple[Path, str, Any]] = {}


def clear_review_cache() -> None:
    """Drop cached review models so the next review reloads from disk."""
    with _REVIEW_CACHE_LOCK:
        _REVIEW_NET_CACHE.clear()


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    rules: Literal["classic-2p-no-swap"]
    board: Literal["square8", "hex8"]
    moves: list[Move] = Field(min_length=1, max_length=512)


def _action(move: Move):
    from app.ai.mcts_tree import _move_key

    # Match serviceMove.ts: passes carry no square, and a single placement
    # may omit its count. The board determines whether it covers a stack.
    if move.type.value.startswith(("no_", "skip_")):
        return move.type, move.player
    if move.type.value == "place_ring":
        count = 1 if move.placement_count is None else move.placement_count
        return move.type, move.player, move.to, count
    if move.type.value == "choose_territory_option":
        # Each host uses its first flood-fill cell as the representative.
        # Keep the full region key (including multiplicity) and actor, not
        # traversal order. Never accept a pointer outside the chosen region.
        regions = move.disconnected_regions
        if not regions or len(regions) != 1 or move.to not in regions[0].spaces:
            raise ValueError("invalid territory representative")
        return _move_key(move.model_copy(update={"to": None}))
    return _move_key(move)


def _replay(request: ReviewRequest):
    from app.game_engine import GameEngine
    from app.rules.default_engine import DefaultRulesEngine
    from app.training.initial_state import create_initial_state

    state = create_initial_state(BoardType(request.board), 2)
    state = state.model_copy(update={"rules_options": {"swapRuleEnabled": False}})
    rules = DefaultRulesEngine()
    decisions = []
    for move in request.moves:
        if (
            state.game_status != GameStatus.ACTIVE
            or move.player != state.current_player
            or not validate_canonical_move(state.current_phase.value, move.type.value).ok
        ):
            raise ValueError("unexpected action")
        legal = rules.get_valid_moves(state, state.current_player)
        key = _action(move)
        matches = [candidate for candidate in legal if _action(candidate) == key]
        if len(matches) != 1:
            raise ValueError("unmatched action")
        # Only the engine-generated candidate is applied, never client metadata.
        played = matches[0]
        decisions.append((state, legal, played))
        state = GameEngine.apply_move(state, played, trace_mode=True)
    if state.game_status != GameStatus.COMPLETED or state.winner not in (1, 2):
        raise ValueError("not a completed win")
    return decisions, state.winner


def _load(board: BoardType):
    from app.ai.neural_net import NeuralNetAI

    # Check the alias, not just the resolved file: either may declare a checksum.
    path = _MODELS / f"canonical_{board.value}_2p.pth"
    target = path.resolve(strict=True)
    digest = checkpoint_digest(path)
    if not digest or not checkpoint_permitted(path, digest):
        with _REVIEW_CACHE_LOCK:
            _REVIEW_NET_CACHE.pop(board, None)
        raise RuntimeError("unavailable review checkpoint")

    with _REVIEW_CACHE_LOCK:
        cached = _REVIEW_NET_CACHE.get(board)
        if cached is not None and cached[0] == target and cached[1] == digest:
            net = cached[2]
            if (
                net.loaded_checkpoint_sha256 == digest
                and net.loaded_checkpoint_path
                and Path(net.loaded_checkpoint_path).resolve() == target
                and path.resolve(strict=True) == target
                and checkpoint_digest(path) == digest
                and checkpoint_permitted(path, digest)
                and not net.per_player_value_heads_trained
            ):
                return net
            _REVIEW_NET_CACHE.pop(board, None)

        config = AIConfig(
            difficulty=8, num_players=2, nn_model_id=str(target), allow_fresh_weights=False
        )
        net = NeuralNetAI(1, config, board_type=board, num_players=2)
        if (
            net.loaded_checkpoint_sha256 != digest
            or not net.loaded_checkpoint_path
            or Path(net.loaded_checkpoint_path).resolve() != target
            or path.resolve(strict=True) != target
            or checkpoint_digest(path) != digest
            or not checkpoint_permitted(path, digest)
            or net.per_player_value_heads_trained
        ):
            _REVIEW_NET_CACHE.pop(board, None)
            raise RuntimeError("expected canonical mover-value checkpoint")
        _REVIEW_NET_CACHE[board] = (target, digest, net)
        return net


def _alternative(state: GameState, legal: list[Move], played: Move, policy: np.ndarray):
    from app.ai.neural_net import encode_move_for_board, get_policy_size_for_board

    if len(legal) < 2 or len(policy) != get_policy_size_for_board(state.board.type):
        return None
    indices = [encode_move_for_board(m, state.board) for m in legal]
    if len(set(indices)) != len(legal) or min(indices) < 0 or max(indices) >= len(policy):
        return None
    weights = policy[indices]
    best = int(weights.argmax())
    if legal[best] == played or np.count_nonzero(weights == weights[best]) != 1:
        return None
    return _public_move(legal[best])


def _public_move(move: Move):
    return move.model_dump(
        mode="json", by_alias=True, exclude_none=True,
        exclude={"timestamp", "id", "move_number", "think_time"},
    )


def _trace(net, decisions, winner):
    import torch

    from app.training.export_core import encode_state_with_history

    history = []
    values = []
    candidates = []
    for offset in range(0, len(decisions), 16):
        batch = decisions[offset:offset + 16]
        stacks, globals_ = [], []
        for state, _, _ in batch:
            stack, features = encode_state_with_history(net, state, history, net.history_length)
            # Retain only actual preceding positions, including across batch boundaries.
            history.append(np.split(stack, net.history_length + 1)[0].copy())
            if len(history) > net.history_length:
                history.pop(0)
            stacks.append(stack)
            globals_.append(features)
        with observe_search() as evidence:
            raw, policies = net.evaluate_batch(
                [s for s, _, _ in batch],
                tensor_input=torch.as_tensor(np.stack(stacks), device=net.device),
                globals_input=torch.as_tensor(np.stack(globals_), device=net.device),
            )
        if evidence.failure or evidence.cnn_positions != len(batch):
            raise ValueError("missing network output")
        scores = checked_values(raw, len(batch))
        if (
            policies.ndim != 2 or len(policies) != len(batch)
            or not np.isfinite(policies).all() or (policies < 0).any()
            or not np.allclose(policies.sum(axis=1), 1, atol=0.005)
        ):
            raise ValueError("invalid policy")
        for decision, score, policy in zip(batch, scores, policies, strict=True):
            state, legal, played = decision
            if abs(score) > 1:
                raise ValueError("invalid value")
            p1 = score if state.current_player == 1 else -score
            values.append([p1, -p1])
            candidates.append(_alternative(state, legal, played, policy))

    # The last frame is a known outcome, not a network guess about a finished board.
    values.append([1, -1] if winner == 1 else [-1, 1])
    drops = []
    for i, preferred in enumerate(candidates):
        if preferred is not None:
            player = decisions[i][0].current_player
            drop = values[i][player - 1] - values[i + 1][player - 1]
            if drop > 0:
                drops.append({"step": i + 1, "player": player, "drop": drop, "preferred": preferred})
    return {"values": values, "drops": sorted(drops, key=lambda d: -d["drop"])[:3]}


@router.post("/ai/review")
def review(request: ReviewRequest):
    try:
        decisions, winner = _replay(request)
    except (ValueError, RuntimeError, TypeError, IndexError, KeyError, AttributeError) as exc:
        raise HTTPException(422, "Unsupported or incomplete recording") from exc
    try:
        net = _load(BoardType(request.board))
        return {
            "rules": request.rules,
            "board": request.board,
            "moves": [_public_move(played) for _, _, played in decisions],
            **_trace(net, decisions, winner),
        }
    except Exception as exc:
        logger.warning("Game review failed for %s: %s", request.board, exc, exc_info=True)
        # A model failure must not be reported as a heuristic or neutral trace.
        raise HTTPException(503, "Network review unavailable") from exc
