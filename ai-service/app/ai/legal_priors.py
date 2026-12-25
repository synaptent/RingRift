"""Shared projection from a policy head to the actual choices at a node.

NeuralNetAI.evaluate_batch supplies probabilities, not logits. Some actions
share an index (in particular, hex choice actions share one sentinel).
Each index contributes only once to the measured mass. Split its weight
between those actions before normalization or Gumbel sampling.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from app.models import BoardType, MoveType

from .inference_evidence import record_fallback


@lru_cache(maxsize=16)
def _policy_index_cache(
    board_type: BoardType,
    board_size: int,
    policy_size: int,
    encoder_tag: str,
) -> dict[tuple[Any, ...], int]:
    """Bounded per-layout cache of canonical ordinary move policy indices."""
    return {}


def _resolve_canonical_index_cache(
    board: Any,
    policy_size: int,
    encode: Any,
    network: Any,
    *,
    hex_encoder: bool,
) -> dict[tuple[Any, ...], int] | None:
    """Return a layout-scoped cache only for unpatched canonical small-board encoders."""
    kind = getattr(board, "type", None)
    size = getattr(board, "size", None)
    if kind not in (BoardType.SQUARE8, BoardType.HEX8) or not isinstance(size, int):
        return None
    owner = getattr(encode, "__self__", None)
    if owner is None or "encode_move" in getattr(owner, "__dict__", {}):
        return None
    owner_cls = type(owner)
    if hex_encoder or kind == BoardType.HEX8:
        if owner_cls.__name__ != "ActionEncoderHex":
            return None
        return _policy_index_cache(kind, size, policy_size, f"hex:{owner_cls.__qualname__}")
    if owner is not network or owner_cls.__name__ != "NeuralNetAI":
        return None
    model_policy_size = getattr(getattr(network, "model", None), "policy_size", None)
    if model_policy_size != policy_size:
        return None
    # Key by board_size / policy layout so MAX_N vs compact heads stay separate.
    return _policy_index_cache(kind, size, policy_size, f"sq:{owner_cls.__qualname__}")


def _threshold() -> float:
    try:
        value = float(os.environ.get("RINGRIFT_MIN_LEGAL_POLICY_MASS", "0.1"))
    except ValueError:
        return 0.1
    return value if 0 <= value <= 1 else 0.1


MIN_LEGAL_POLICY_MASS = _threshold()


@dataclass(frozen=True)
class LegalPrior:
    probabilities: np.ndarray
    legal_mass: float | None
    ordinary_mass: float | None
    source: str

    def logits(self) -> np.ndarray:
        if self.source != "network":
            return np.zeros(len(self.probabilities), dtype=np.float32)
        return np.log(np.maximum(self.probabilities, 1e-10)).astype(np.float32)


def uniform_prior(count: int, failure: str | None = None) -> LegalPrior:
    if failure:
        record_fallback(failure)
    return LegalPrior(np.full(count, 1 / max(1, count)), None, None, failure or "uniform")


class PolicyError(ValueError):
    """Invalid network output cannot be retained in the search cache."""


def checked_policy(row: Any, board: Any, network: Any, *, hex_encoder: bool = False):
    """Check an entire policy row before using it or recording a cache entry."""
    if hasattr(row, "detach"):
        # Transfer a tensor once, never synchronise the device per legal action.
        row = row.detach().float().cpu().numpy()
    vector = np.asarray(row)
    if vector.ndim != 1 or not vector.size or vector.dtype.kind not in "fiu":
        raise PolicyError("policy_shape_mismatch")

    kind = getattr(board, "type", None)
    special = None
    if hex_encoder or kind in (BoardType.HEX8, BoardType.HEXAGONAL):
        from .canonical_move_encoding import get_encoder_for_board

        encoder = get_encoder_for_board(kind)
        if encoder is None or vector.size != encoder.policy_size:
            raise PolicyError("policy_shape_mismatch")
        encode = encoder.encode_move
        special = encoder.special_base
    else:
        # Square checkpoints may use a legacy MAX_N head. Respect the
        # declared layout and its move encoder rather than inferring from N.
        expected = getattr(getattr(network, "model", None), "policy_size", None)
        if isinstance(expected, int) and expected > 0 and expected != vector.size:
            raise PolicyError("policy_shape_mismatch")
        encode = network.encode_move

    # min/max propagate NaNs and catch infinities even on illegal actions.
    if not (0 <= vector.min() and 0 < vector.max() <= 1):
        raise PolicyError("neural_inference_failed")

    return vector, encode, special


def project_policy(
    row: Any,
    moves: list,
    board: Any,
    network: Any,
    *,
    minimum: float = MIN_LEGAL_POLICY_MASS,
    hex_encoder: bool = False,
) -> LegalPrior:
    """Use weak inference as an observation, and malformed inference as a failure.

    A small finite mass on legal actions is common for a policy trained on
    other phases. In that case keep the network value and decline its ranking.
    A broken prediction must be visible to the serving and qualification paths.
    """
    count = len(moves)
    if not count:
        return uniform_prior(0)
    try:
        vector, encode, special = checked_policy(row, board, network, hex_encoder=hex_encoder)
        index_cache = _resolve_canonical_index_cache(
            board, vector.size, encode, network, hex_encoder=hex_encoder
        )
        groups: dict[int, list[int]] = {}
        ordinary: set[int] = set()
        for i, move in enumerate(moves):
            action = getattr(move, "type", None)
            to_pos = getattr(move, "to", None)
            if (
                index_cache is not None
                and to_pos is not None
                and action in (MoveType.PLACE_RING, MoveType.MOVE_STACK)
            ):
                from_pos = getattr(move, "from_pos", None)
                geom_key = (
                    action,
                    None if from_pos is None else (from_pos.x, from_pos.y, from_pos.z),
                    (to_pos.x, to_pos.y, to_pos.z),
                    getattr(move, "placement_count", None),
                    getattr(move, "placed_on_stack", None),
                )
                cached_idx = index_cache.get(geom_key)
                if cached_idx is not None:
                    idx = cached_idx
                else:
                    idx = encode(move, board)
                    if 0 <= idx < vector.size and len(index_cache) < vector.size:
                        index_cache[geom_key] = idx
            else:
                idx = encode(move, board)
            if idx < 0:
                continue
            if idx >= vector.size:
                return uniform_prior(count, "policy_shape_mismatch")
            groups.setdefault(idx, []).append(i)
            name = getattr(action, "value", str(action))
            if idx != special and not name.startswith(("skip_", "no_")) and name != "swap_sides":
                ordinary.add(idx)

        legal_mass = math.fsum(float(vector[index]) for index in groups)
        ordinary_mass = math.fsum(float(vector[index]) for index in ordinary)
        if legal_mass > 1.001:
            return uniform_prior(count, "neural_inference_failed")
        if legal_mass <= 0 or legal_mass < minimum or (ordinary and ordinary_mass < minimum):
            source = "unencoded" if not groups else "low_mass"
            return LegalPrior(np.full(count, 1 / count), legal_mass, ordinary_mass, source)

        # An unencoded move is still legal. Assign it average weight rather
        # than giving it a veto or excluding it from exploration.
        encoded_count = sum(map(len, groups.values()))
        weights = np.full(count, legal_mass / encoded_count)
        for index, positions in groups.items():
            weights[positions] = float(vector[index]) / len(positions)
        weights /= weights.sum()
        return LegalPrior(weights, legal_mass, ordinary_mass, "network")
    except PolicyError as exc:
        return uniform_prior(count, str(exc))
    except (AttributeError, IndexError, KeyError, OverflowError, RuntimeError, TypeError, ValueError):
        return uniform_prior(count, "neural_inference_failed")
