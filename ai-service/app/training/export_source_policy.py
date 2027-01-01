"""Shared replay source checks for sequential and parallel exports."""

from __future__ import annotations

import json
import os
from typing import Any

from app.training.training_exclusions import has_reserved_id, source_is_reserved


def _is_truthy_db_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _metadata_dict_from_game_meta(meta: dict) -> dict:
    metadata_json_raw = meta.get("metadata_json")
    if not metadata_json_raw:
        return {}
    try:
        parsed = json.loads(metadata_json_raw) if isinstance(metadata_json_raw, str) else metadata_json_raw
    except (json.JSONDecodeError, TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _categorize_game_source(source_raw: str) -> str:
    source = source_raw.lower()
    if "gauntlet" in source:
        return "gauntlet"
    if "tournament" in source:
        return "tournament"
    if "human" in source:
        return "human"
    if source_is_reserved(source):
        return "evaluation"
    if "sandbox" in source:
        return "sandbox"
    return "selfplay"


def has_human_player(metadata: dict) -> bool:
    types = metadata.get("playerTypes")
    if isinstance(types, list) and any(str(t).lower() == "human" for t in types):
        return True
    players = metadata.get("players")
    return isinstance(players, list) and any(
        isinstance(p, dict) and str(p.get("playerType") or p.get("type")).lower() == "human" for p in players
    )


def _human_or_sandbox_game_is_training_ready(meta: dict, metadata_dict: dict) -> bool:
    """Honor the registry's human exclusion and require independent parity for sandbox AI."""
    if any(_is_truthy_db_value(row.get("excluded_from_training")) for row in (meta, metadata_dict)):
        return False
    sources = [str(row.get("source") or "").lower() for row in (meta, metadata_dict)]
    if any("quarantine" in source or "human" in source for source in sources):
        return False
    if has_human_player(metadata_dict):
        return False
    types = metadata_dict.get("playerTypes")
    if not any("sandbox" in source for source in sources):
        return True
    # Metadata can be submitted by a client. Only a trusted database check counts.
    return (
        str(meta.get("parity_status", "")).lower() == "passed"
        and isinstance(types, list)
        and len(types) == meta.get("num_players", len(types))
        and len(types) >= 2
        and all(str(t).lower() == "ai" for t in types)
    )


def source_is_eligible(
    meta: dict,
    metadata: dict,
    include_sources: set[str] | None,
    exclude_sources: set[str] | None,
) -> bool:
    """Source selection cannot override a training exclusion or missing sandbox parity."""
    if not _human_or_sandbox_game_is_training_ready(meta, metadata):
        return False
    # Either source can veto a row. A selfplay label must not hide a
    # tournament origin in the embedded metadata or a known held-out ID.
    if has_reserved_id(meta) or has_reserved_id(metadata):
        return False
    categories = {
        _categorize_game_source(str(row["source"]))
        for row in (meta, metadata) if row.get("source")
    } or {"selfplay"}
    if include_sources is not None and "all" not in include_sources and not categories <= include_sources:
        return False
    return exclude_sources is None or categories.isdisjoint(exclude_sources)


def resolve_sample_limit(max_games: int | None, max_samples: int | None) -> int | None:
    """Resolve the coordinator default before looking up or publishing an export."""
    if max_games is not None and max_games < 1:
        raise ValueError("--max-games must be >= 1")
    if max_samples is None and (raw := os.environ.get("RINGRIFT_MAX_EXPORT_SAMPLES")):
        try:
            max_samples = int(raw)
        except ValueError as exc:
            raise ValueError("RINGRIFT_MAX_EXPORT_SAMPLES must be a positive integer") from exc
    if max_samples is not None and max_samples < 1:
        raise ValueError("--max-samples or RINGRIFT_MAX_EXPORT_SAMPLES must be >= 1")
    return max_samples


class RequiresSerialPolicy(ValueError):
    """The requested labels cannot be represented by the one-hot worker."""


def needs_serial_options(args: Any) -> bool:
    """Options handled only by the reference exporter must never be silently dropped."""
    return bool(
        args.parity_fixtures_dir is not None
        or args.max_move_index is not None
        or args.no_rank_aware_values
        or args.exclude_recovery
        or args.min_quality is not None
        or args.min_elo is not None
        or args.quality_weighted
        or args.quality_tier not in (None, "bootstrap")
        or getattr(args, "policy_targets", "all") != "all"
        or getattr(args, "learn_from", "all") != "all"
    )
