#!/usr/bin/env python3
"""Minimal standalone AlphaZero training loop for a single GPU node.

Runs the complete self-improvement cycle with ZERO external dependencies
(no S3, P2P, coordinator, daemons, work queue, event bus).

Usage:
    cd ~/ringrift/ai-service && export PYTHONPATH=.
    python scripts/minimal_alphazero_loop.py \
        --model models/canonical_hex8_2p.pth \
        --iterations 20 --games-per-iter 300 --eval-games 100 --budget 128
"""
from __future__ import annotations

import argparse, contextlib, hashlib, json, logging, math, os, random, re, shutil, socket, subprocess
import sys, tempfile, time, uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if not os.environ.get("RINGRIFT_DISABLE_TORCH_COMPILE"):
    os.environ["RINGRIFT_DISABLE_TORCH_COMPILE"] = "1"

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ai.feature_versions import UnusableFeatureVersion, file_feature_version
from app.ai.gumbel_mcts_ai import GumbelMCTSAI
from app.models import AIConfig, BoardType, GameStatus, Move
from app.training.checked_games import MARKS, OPTION, JoinedGames, add_option, refuse_unchecked_files
from app.training.data_quality import embed_checksums_in_save_kwargs, take_checksums
from app.training.env import TrainingEnvConfig, get_theoretical_max_moves, make_env
from app.training.training_exclusions import TrainingExclusion
from app.utils.file_utils import atomic_write, write_atomic
from scripts.lib.loop_self_healing import (
    FailureContext,
    attempt_recovery,
    reset_recovery_counts,
)
from scripts.lib.minimal_loop_strategy import recommend_transfer_source, resolve_loop_profile
from scripts.lib.model_quality_gate import QualityGateTracker, check_model_quality
from scripts.lib.plateau_detector import detect_plateau
from scripts.lib.training_probes import run_training_probes

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("minimal_alphazero")

# Defaults — overridden by --board-type and --num-players CLI args
BOARD_TYPE = "hex8"
BOARD_ENUM = BoardType.HEX8
NUM_PLAYERS = 2
MODEL_VERSION = "v2"  # Overridden by --model-version CLI arg
FEATURE_VERSION = 2  # Overridden by --feature-version CLI arg; 3 disables placement-validity shortcut (c790d339f)
MAX_MOVES = 800
INITIAL_ESTIMATED_ELO = 1500.0
# Exit code if training would refuse a file. minimal_loop_supervisor.sh and restart_dead_loops.sh know it:
# starting the loop again can't help, so they don't
REFUSED_FILES = 78

BOARD_TYPE_MAP = {
    "hex8": BoardType.HEX8,
    "hexagonal": BoardType.HEXAGONAL,
    "square8": BoardType.SQUARE8,
    "square19": BoardType.SQUARE19,
}


def _make_ai(player: int, model_path: str, budget: int,
             randomness: float = 0.0,
             *,
             rng_seed: int | None = None,
             num_players: int | None = None) -> GumbelMCTSAI:
    effective_num_players = NUM_PLAYERS if num_players is None else int(num_players)
    cfg = AIConfig(difficulty=9, randomness=randomness, use_neural_net=True,
                   gumbel_simulation_budget=budget, nn_model_id=model_path,
                   allow_fresh_weights=False, use_gpu_tree=True,
                   num_players=effective_num_players,
                   rng_seed=rng_seed,
                   nn_model_version=MODEL_VERSION if MODEL_VERSION != "v2" else None,
                   feature_version=FEATURE_VERSION)
    return GumbelMCTSAI(player, cfg, BOARD_ENUM)


def _serialize_move(move: Move, policy: dict | None, phase: str, num: int) -> dict:
    d = move.model_dump(by_alias=True, exclude_none=True, mode="json")
    if phase and "phase" not in d:
        d["phase"] = phase
    d["moveNumber"] = num
    if policy:
        d["mcts_policy"] = policy
    d["policy_target"] = bool(policy)
    return d


def _extract_policy(ai: GumbelMCTSAI) -> dict[str, float]:
    if not hasattr(ai, "_last_search_actions") or ai._last_search_actions is None:
        return {}
    total = sum(a.visit_count for a in ai._last_search_actions)
    if total == 0:
        return {}
    pol = {}
    for a in ai._last_search_actions:
        if a.visit_count > 0:
            m = a.move
            key = m.type.value
            if m.from_pos:
                key += f"_{m.from_pos.x},{m.from_pos.y}"
            if m.to:
                key += f"_{m.to.x},{m.to.y}"
            pol[key] = a.visit_count / total
    return pol


def _make_env():
    tmax = get_theoretical_max_moves(BOARD_ENUM, NUM_PLAYERS)
    return make_env(TrainingEnvConfig(board_type=BOARD_ENUM, num_players=NUM_PLAYERS,
                                     max_moves=int(tmax * 1.5)))


def _play_game(env, ai_players: dict[int, GumbelMCTSAI], idx: int, seed: int):
    gseed = (seed + idx * 1_000_003) & 0xFFFFFFFF
    for p, ai in ai_players.items():
        if hasattr(ai, "reset_for_new_game"):
            ai.reset_for_new_game(rng_seed=(gseed + p * 97_911) & 0xFFFFFFFF)
    state = env.reset(seed=gseed)
    init = state.model_dump(by_alias=True, exclude_none=True, mode="json")
    moves, mc = [], 0
    while state.game_status == GameStatus.ACTIVE and mc < MAX_MOVES:
        cp = state.current_player
        ai = ai_players.get(cp)
        if ai is None:
            break
        ai.player_number = cp
        legal = env.legal_moves()
        if not legal:
            break
        sel = ai.select_move(state)
        if sel is None:
            break
        if sel not in legal:
            sel = legal[random.randint(0, len(legal) - 1)]
        phase = state.current_phase.value if hasattr(state.current_phase, "value") else str(state.current_phase)
        moves.append(_serialize_move(sel, _extract_policy(ai), phase, len(moves) + 1))
        state, _, done, info = env.step(sel)
        mc += 1
        # The environment also plays the steps without a choice, such as no_line_action.
        # They are moves of the game (RR-CANON-R075): without them it doesn't replay
        for auto in info["auto_generated_moves"]:
            moves.append(_serialize_move(auto, None, "", len(moves) + 1))
        if done:
            break
    winner = state.winner if state.game_status == GameStatus.COMPLETED else None
    return {"game_id": str(uuid.uuid4()), "board_type": BOARD_TYPE,
            "num_players": NUM_PLAYERS, "winner": winner,
            "status": state.game_status.value, "num_moves": len(moves),
            "moves": moves, "initial_state": init,
            "final_state": state.model_dump(by_alias=True, exclude_none=True, mode="json"),
            "timestamp": datetime.now(timezone.utc).isoformat()}


def _count_valid_games(path: Path) -> tuple[int, dict[int, int]]:
    """Count well-formed JSONL game records. Stops at first corrupt line.

    Returns (game_count, wins_by_player). Caller rewrites the file truncated
    to game_count lines so appended resumes don't leave garbage trailing a
    corrupt line.
    """
    wins: dict[int, int] = {p: 0 for p in range(1, NUM_PLAYERS + 1)}
    count = 0
    if not path.exists():
        return 0, wins
    try:
        with open(path) as f:
            for line in f:
                if not line.strip():
                    break
                try:
                    g = json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    break
                w = g.get("winner")
                if w in wins:
                    wins[w] += 1
                count += 1
    except OSError:
        return 0, {p: 0 for p in range(1, NUM_PLAYERS + 1)}
    return count, wins


def _truncate_jsonl_to(path: Path, keep_count: int) -> None:
    """Rewrite path keeping only the first `keep_count` valid JSON lines.

    Called before append-mode resume so partial/corrupt trailing data is
    discarded and the file is a clean prefix of what's needed.
    """
    if keep_count == 0:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return
    tmp_path: Path | None = None
    try:
        kept: list[str] = []
        with open(path) as f:
            for line in f:
                if len(kept) >= keep_count:
                    break
                try:
                    json.loads(line)
                except (json.JSONDecodeError, ValueError):
                    break
                kept.append(line if line.endswith("\n") else line + "\n")
        fd, tmp_name = tempfile.mkstemp(
            dir=str(path.parent), prefix=path.name + ".", suffix=".tmp"
        )
        tmp_path = Path(tmp_name)
        with os.fdopen(fd, "w") as f:
            f.writelines(kept)
        shutil.copymode(path, tmp_path)
        os.replace(tmp_path, path)
        tmp_path = None
    except OSError as exc:
        logger.warning("could not truncate %s to %d lines: %s", path, keep_count, exc)
    finally:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _promotion_elo_delta(win_rate: float, num_players: int) -> float:
    """Estimate Elo gain from a promotion against the fair-seat baseline."""
    if not 0.0 < win_rate < 1.0 or num_players < 2:
        return 0.0

    # Preserve the legacy 2p arithmetic exactly so existing 2p Elo history
    # remains stable while multiplayer configs get the fair-baseline correction.
    if num_players == 2:
        return 400.0 * math.log10(win_rate / (1.0 - win_rate))

    fair_win_rate = 1.0 / float(num_players)
    if not 0.0 < fair_win_rate < 1.0:
        return 0.0

    fair_odds = fair_win_rate / (1.0 - fair_win_rate)
    odds = win_rate / (1.0 - win_rate)
    return 400.0 * math.log10(odds / fair_odds)


def _has_no_decisive_games(evaluation: Any) -> bool:
    """True when win counts are recorded and candidate_wins + best_wins == 0."""
    if not isinstance(evaluation, dict):
        return False
    cw = evaluation.get("candidate_wins")
    bw = evaluation.get("best_wins")
    if isinstance(cw, bool) or isinstance(bw, bool):
        return False
    if not isinstance(cw, int) or not isinstance(bw, int):
        return False
    return cw + bw == 0


def _extract_metric_win_rate(metric: dict[str, Any]) -> float | None:
    evaluation = metric.get("evaluation")
    if not isinstance(evaluation, dict):
        return None
    win_rate = evaluation.get("win_rate")
    if isinstance(win_rate, bool):
        return None
    if isinstance(win_rate, (int, float)):
        return float(win_rate)
    return None


def _recompute_progress_from_metrics(
    metrics_history: list[dict[str, Any]],
    num_players: int,
    *,
    initial_elo: float = INITIAL_ESTIMATED_ELO,
) -> tuple[int, float]:
    """Replay historical promotions so resumed Elo uses the current formula."""
    promos = 0
    elo = initial_elo
    saw_promotion_marker = False

    for metric in metrics_history:
        if "promoted" in metric:
            saw_promotion_marker = True
        if not metric.get("promoted"):
            continue
        promos += 1
        win_rate = _extract_metric_win_rate(metric)
        if win_rate is None:
            continue
        if _has_no_decisive_games(metric.get("evaluation")):
            continue
        elo += _promotion_elo_delta(win_rate, num_players)

    if saw_promotion_marker or not metrics_history:
        return promos, elo

    latest = metrics_history[-1]
    fallback_promos = latest.get("total_promotions")
    fallback_elo = latest.get("estimated_elo")
    if isinstance(fallback_promos, int) and isinstance(fallback_elo, (int, float)):
        return fallback_promos, float(fallback_elo)

    return promos, elo


def run_selfplay(model_path: str, n_games: int, out: Path, budget: int,
                  randomness: float = 0.25) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)

    # Game-granular resume: reuse any completed games already on disk from
    # a prior run of this same iteration. Truncate the JSONL to the last
    # valid line before appending, so restart never duplicates or corrupts
    # games.
    resume_start, wins = _count_valid_games(out)
    _truncate_jsonl_to(out, resume_start)

    if resume_start >= n_games:
        logger.info(f"  selfplay already complete: {resume_start}/{n_games} games on disk")
        result: dict[str, Any] = {"completed": resume_start, "elapsed_s": 0.0}
        for p in wins:
            result[f"p{p}_wins"] = wins[p]
        return result

    env = _make_env()
    # Use exploration noise (randomness > 0) for training data diversity
    ais = {p: _make_ai(p, model_path, budget, randomness=randomness)
           for p in range(1, NUM_PLAYERS + 1)}
    # Use os.urandom for entropy instead of Python random (which may share state)
    seed = int.from_bytes(os.urandom(4), "big")
    if resume_start > 0:
        logger.info(f"  selfplay resume: {resume_start}/{n_games} already done, continuing from game {resume_start}")
    logger.info(f"  selfplay seed={seed}")
    done_n, t0 = resume_start, time.time()
    with open(out, "a") as f:
        for i in range(resume_start, n_games):
            try:
                g = _play_game(env, ais, i, seed)
                f.write(json.dumps(g) + "\n")
                f.flush()  # Durable per-game so SIGTERM loses at most the in-flight game
                w = g.get("winner")
                if w in wins:
                    wins[w] += 1
                done_n += 1
                if (i + 1) % max(1, n_games // 10) == 0:
                    wstr = " ".join(f"P{p}={wins[p]}" for p in sorted(wins))
                    logger.info(f"  selfplay {i+1}/{n_games} {wstr} ({time.time()-t0:.0f}s)")
            except Exception as e:
                logger.warning(f"  game {i} failed: {e}")
    el = time.time() - t0
    logger.info(f"  selfplay done: {done_n}/{n_games} in {el:.0f}s")
    result = {"completed": done_n, "elapsed_s": el}
    for p in wins:
        result[f"p{p}_wins"] = wins[p]
    return result


def export_npz(jsonl: Path, npz: Path) -> bool:
    # The games have the moves without a choice too. Without them the converter leaves the game out.
    # The converter publishes atomically. Check its exit before using the output.
    # v4 and v5-heavy need v3 encoder (64 channels); v2 uses v2 encoder (40 channels)
    encoder = "v3" if MODEL_VERSION in ("v4", "v5-heavy") else "v2"
    cmd = [sys.executable, str(SCRIPT_DIR / "jsonl_to_npz.py"),
           "--input", str(jsonl), "--output", str(npz),
           "--board-type", BOARD_TYPE, "--num-players", str(NUM_PLAYERS),
           "--encoder-version", encoder,
           "--feature-version", str(FEATURE_VERSION),
           "--gpu-selfplay"]
    if MODEL_VERSION in ("v5", "v5-gnn", "v5-heavy"):
        cmd.append("--include-heuristics")
    logger.info(f"  exporting {jsonl.name} -> {npz.name}")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        logger.error(f"  export failed: {r.stderr[-500:]}")
        return False
    if not npz.exists():
        logger.error("  export produced no file")
        return False
    try:
        d = np.load(npz, allow_pickle=True)
        n_samples = len(d["features"])
        n_channels = d["features"].shape[1] if len(d["features"].shape) >= 2 else 0
        fsum = float(d["features"].sum())
        logger.info(f"  exported {n_samples} samples, {n_channels}ch (checksum={fsum:.1f})")
        # Contract validation: catch encoding mismatches immediately
        # v4/v5-heavy use v3 encoder (64ch for hex); v2 uses default (40ch)
        try:
            from app.training.board_encoding_contract import get_expected_channels
            expected = get_expected_channels(BOARD_ENUM)
            if MODEL_VERSION in ("v4", "v5-heavy"):
                # v3 encoder produces 64ch for hex boards
                expected_v3 = 64 if "hex" in BOARD_TYPE else expected
                if n_channels != expected_v3:
                    logger.error(
                        f"  ENCODING MISMATCH: NPZ has {n_channels}ch but "
                        f"{MODEL_VERSION} expects {expected_v3}ch for {BOARD_TYPE}."
                    )
                    return False
            elif n_channels != expected:
                logger.error(
                    f"  ENCODING MISMATCH: NPZ has {n_channels}ch but contract "
                    f"expects {expected}ch for {BOARD_TYPE}. Training will fail!"
                )
                return False
        except ImportError:
            pass
    except Exception as e:
        logger.error(f"  NPZ validation FAILED: {e}")
        return False
    return True


class _FeatureVersionError(TrainingExclusion):
    """An incompatible input version that the restart supervisor cannot fix."""


def _check_feature_versions(paths: list[Path], *, upcoming_export: bool = False) -> None:
    """Check every shard before one file's metadata can label another file's rows."""
    unmarked = marked = None
    for path in paths:
        try:
            version = file_feature_version(path)
        except UnusableFeatureVersion as exc:
            # A bad version is permanent. Ordinary read errors must still reach the supervisor.
            raise _FeatureVersionError(f"Cannot read feature version of {path}: {exc}") from exc
        if version is None:
            unmarked = path
        elif version != FEATURE_VERSION:
            raise _FeatureVersionError(f"{path} has feature version {version}, expected {FEATURE_VERSION}")
        else:
            marked = path

    # Preserve all-legacy inputs without silently assigning a version to them.
    if unmarked is not None and (marked is not None or upcoming_export):
        other = marked if marked is not None else f"the upcoming version {FEATURE_VERSION} export"
        raise _FeatureVersionError(f"{unmarked} has no feature version and cannot be combined with {other}")


def _combine_npz_files(npz_files: list[Path], output_path: Path) -> tuple[Path, int] | None:
    """Merge multiple local/supplemental NPZ shards into one training file."""

    if len(npz_files) <= 1:
        return None

    from app.training.training_exclusions import check_original, check_training_input

    check_original(output_path)
    _check_feature_versions(npz_files)
    arrays: dict[str, list[np.ndarray]] = {}
    scalars: dict[str, np.ndarray] = {}
    joined = JoinedGames()
    has_checksums = False
    sample_count = 0
    for npz_file in npz_files:
        check_training_input(npz_file)
        with np.load(str(npz_file), allow_pickle=True) as loaded:  # trusted local training data
            data = {key: loaded[key] for key in loaded.files}
        has_checksums |= take_checksums(data, npz_file)
        rows = len(data["features"])
        use = joined.add(npz_file.name, data, rows)
        sample_count += int(use.sum())
        for key, value in data.items():
            if key == "feature_version":
                # A one-element version array is metadata even for a one-row shard.
                scalars[key] = value.reshape(())
                continue
            if key == "game_ids" and (value.ndim != 1 or len(value) != rows):
                raise ValueError("Incomplete game IDs in combined training data")
            if hasattr(value, "shape") and len(value.shape) > 0:
                arrays.setdefault(key, []).append(value[use] if len(value) == rows else value)
            else:
                scalars[key] = value

    merged: dict[str, np.ndarray] = {}
    for key, values in arrays.items():
        if key == "game_ids" and (len(values) != len(npz_files) or sum(map(len, values)) != sample_count):
            raise ValueError("Incomplete game IDs in combined training data")
        merged[key] = np.concatenate(values) if len(values) > 1 else values[0]
    for key, value in scalars.items():
        if key not in merged:
            merged[key] = value
    for name in MARKS:  # So far those of any file
        merged.pop(name, None)
    merged.update(joined.marks())
    if has_checksums:
        merged = embed_checksums_in_save_kwargs(merged)

    np.savez_compressed(str(output_path), **merged)
    n_samples = int(len(merged.get("features", [])))
    return output_path, n_samples


def _legacy_iterations(wdir: Path) -> set[int]:
    """Only a contiguous series can serve as a pre-metrics resume point."""
    found = set()
    for path in wdir.glob("iter_*.npz"):
        suffix = path.stem[5:]
        if not suffix.isascii() or not suffix.isdecimal():
            continue
        index = int(suffix)
        if index > 0 and path.name == f"iter_{index:03d}.npz":
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Invalid iteration file: {path}")
            found.add(index)
    if found and max(found) != len(found):
        raise ValueError("Cannot infer completed iterations from a gap without metrics")
    return found


def _digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resume_key(identity: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _adopt_legacy_prefix(wdir: Path, logf: Path) -> dict[str, str]:
    """Freeze the contiguous pre-metrics prefix before the first fresh export."""
    boundary = logf.with_name(logf.name + ".legacy-prefix.json")
    if boundary.exists():
        record = json.loads(boundary.read_text())
        digests = record["inputs"]
        names = [f"iter_{i:03d}.npz" for i in range(1, len(digests) + 1)]
        if (record["directory"] != str(wdir.resolve()) or list(digests) != names
                or not logf.exists()):
            raise ValueError("Ambiguous legacy resume boundary")
        return digests
    if logf.exists():
        return {}
    inputs = {}
    for i in sorted(_legacy_iterations(wdir)):
        name = f"iter_{i:03d}.npz"
        inputs[name] = _digest_file(wdir / name)
    if inputs:
        # An interrupted adoption leaves evidence. A missing log after
        # publication is ambiguous and needs explicit reconciliation.
        record = {"directory": str(wdir.resolve()), "inputs": inputs}
        write_atomic(boundary, json.dumps(record), sync=True)
    logf.touch(exist_ok=False)
    return inputs


def _validate_quality_fingerprint(fp: dict) -> None:
    from scripts.lib.data_quality_sentinel import DataFingerprint

    # The general sentinel reader tolerates incomplete observations. A
    # malformed committed comparison must not quietly disable the gate.
    if not isinstance(fp, dict) or fp.keys() != DataFingerprint.__dataclass_fields__.keys():
        raise ValueError("Invalid quality history fields")
    for field in ("n_samples", "n_channels"):
        if type(fp[field]) is not int or fp[field] <= 0:
            raise ValueError("Invalid quality history counts")
    for field, value in fp.items():
        if field in ("feature_means", "feature_stds"):
            if not isinstance(value, list) or len(value) != fp["n_channels"]:
                raise ValueError("Invalid quality history channels")
            values = value
        else:
            values = [value]
        if any(type(x) not in (float, int) or not math.isfinite(x) for x in values):
            raise ValueError("Invalid quality history value")


def _verify_legacy_quality(wdir: Path, metrics: list[dict], legacy: dict[int, dict]) -> None:
    """Bind each old fingerprint to one observation between consecutive commits."""
    from scripts.lib.data_quality_sentinel import HISTORY_FILENAME

    def timestamp(row: dict) -> datetime:
        try:
            value = datetime.fromisoformat(row["timestamp"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Missing or invalid quality history timestamp") from exc
        if value.tzinfo is None:
            raise ValueError("Ambiguous quality history timezone")
        return value

    history = wdir / HISTORY_FILENAME
    if history.is_symlink() or not history.is_file():
        raise ValueError("Missing legacy quality history")
    # Before the upgrade the sentinel wrote before training and metrics
    # committed after evaluation. An attempt after a commit cannot supply
    # its fingerprint. Multiple possible attempts are ambiguous, even if
    # one matches the surviving file. Never copy an unbound log tail.
    with history.open() as stream:
        entries = [json.loads(line) for line in stream if line.strip()]
    times = [timestamp(entry) for entry in entries]
    if any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError("Ambiguous quality history order")
    cursor = 0
    previous = None
    for row in metrics:
        commit = timestamp(row)
        if previous is not None and commit <= previous:
            raise ValueError("Ambiguous quality history commit order")
        previous = commit
        start = cursor
        while cursor < len(times) and times[cursor] < commit:
            cursor += 1
        if cursor < len(times) and times[cursor] == commit:
            raise ValueError("Ambiguous quality history timestamp")
        index = row["iteration"]
        if index in legacy:
            if cursor - start != 1 or entries[start].get("fingerprint") != legacy[index]:
                raise ValueError(f"Unmatched legacy quality history for iteration {index}")
        if index == max(legacy):
            break


def _restore_input_receipts(
    receipt: dict, current: str, expected: dict[str, str], completed: set[int],
) -> None:
    # A prior upgraded iteration may be the first byte-level record for a
    # legacy training input. Keep that stronger identity on every restart.
    def remember(name: str, digest: str) -> None:
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError(f"Invalid iteration digest for {name}")
        if expected.setdefault(name, digest) != digest:
            raise ValueError(f"Conflicting iteration digests for {name}")

    remember(current, receipt["iteration_sha256"])
    for entry in receipt.get("inputs", []):
        name = Path(entry["path"]).name
        if not name.startswith("iter_"):
            old_path = Path(entry["path"])
            if not old_path.is_absolute() or old_path != old_path.resolve():
                raise ValueError(f"Ambiguous supplemental input identity: {old_path}")
            remember(str(old_path), entry["sha256"])
            continue  # external files are identified by their full path
        match = re.fullmatch(r"iter_([0-9]+)\.npz", name)
        if match is None:
            raise ValueError(f"Invalid iteration receipt: {name}")
        index = int(match[1])
        if index not in completed or name != f"iter_{index:03d}.npz":
            raise ValueError(f"Ineligible iteration receipt: {name}")
        remember(name, entry["sha256"])


def _resume_quality_history(
    wdir: Path, metrics: list[dict], completed: set[int], expected: dict[str, str],
    *, first_iteration: int, train_window: int, check_quality: bool,
) -> list[dict]:
    """Verify all selected legacy inputs but restore only five sentinel comparisons."""
    from scripts.lib.data_quality_sentinel import compute_fingerprint

    by_iteration = {row["iteration"]: row for row in metrics}
    # The numeric training interval can be wider or narrower than the last
    # five eligible observations, especially when a prior iteration failed.
    comparisons = set(sorted(completed)[-5:]) if check_quality else set()
    selected = {i for i in completed if first_iteration - train_window < i < first_iteration}
    recent = []
    legacy = {}
    for index in sorted(comparisons | selected):
        path = wdir / f"iter_{index:03d}.npz"
        row = by_iteration.get(index, {})
        stored = row.get("data_quality_fingerprint")
        if "data_quality_fingerprint" in row:
            _validate_quality_fingerprint(stored)
        if path.name in expected and (index not in comparisons or stored is not None):
            # _prepare_training_data rechecks the recorded digest on use.
            if index in comparisons:
                recent.append(stored)
            continue

        # Old metrics have neither a digest nor a fingerprint. Require a
        # matching timed observation before adopting their current bytes.
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
            raise ValueError(f"Ambiguous quality history for {path}")
        from app.training.training_exclusions import check_training_input

        check_training_input(path)
        digest = _digest_file(path)
        if path.name in expected and expected[path.name] != digest:
            raise ValueError(f"Changed quality history input: {path}")
        fingerprint = asdict(compute_fingerprint(str(path)))
        _validate_quality_fingerprint(fingerprint)
        if stored is not None and stored != fingerprint:
            raise ValueError(f"Changed quality history fingerprint: {path}")
        if path.name not in expected:
            legacy[index] = fingerprint
        expected[path.name] = digest
        if index in comparisons:
            recent.append(fingerprint)

    if legacy:
        _verify_legacy_quality(wdir, metrics, legacy)
    return recent


def _training_inputs(
    current: Path, iteration: int, window: int, completed: set[int], supplemental: Path | None,
) -> list[Path]:
    """Reconstruct the numeric window on this run, never from directory order."""
    wdir = current.parent
    if iteration < 1 or window < 1 or current.name != f"iter_{iteration:03d}.npz":
        raise ValueError("Invalid training window or current iteration")
    inputs = []
    for index in range(max(1, iteration - window + 1), iteration):
        path = wdir / f"iter_{index:03d}.npz"
        if index in completed:
            inputs.append(path)
    inputs.append(current)
    if supplemental is not None:
        if supplemental.samefile(wdir):
            raise ValueError("Supplemental inputs must be outside the iteration directory")
        extras = sorted(supplemental.glob("*.npz"))
        if any(p.name.startswith(("iter_", "combined_")) for p in extras):
            raise ValueError("Iteration outputs cannot be supplemental inputs")
        inputs.extend(extras[-window:])
    seen = set()
    for path in inputs:
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected a regular training file: {path}")
        stat = path.stat()
        key = (stat.st_dev, stat.st_ino)
        if key in seen or (path.parent != wdir and stat.st_nlink > 1):
            raise ValueError(f"Repeated training file: {path}")
        seen.add(key)
    return inputs


def _publish_fresh_npz(staged: Path, live: Path) -> None:
    """A producer must write its own fresh output, even when live already exists."""
    from app.utils.npz_publication import publish_npz

    if staged.is_symlink() or not staged.is_file():
        raise ValueError(f"No fresh output for {live.name}")

    def validate(path: Path) -> None:
        _check_feature_versions([path])
        with np.load(path, allow_pickle=False) as data:
            if len(data["features"]) == 0:
                raise ValueError(f"Empty training file: {live.name}")

    from app.training.training_exclusions import check_original

    check_original(live)
    publish_npz(live, staged.replace, validate, archive_existing=True)


def _prepare_training_data(
    current: Path, iteration: int, window: int, completed: set[int], supplemental: Path | None,
    expected: dict[str, str],
) -> tuple[Path, dict[str, Any]]:
    from app.training.training_exclusions import check_training_input

    inputs = _training_inputs(current, iteration, window, completed, supplemental)
    for path in inputs:
        check_training_input(path)
    records = [{"path": str(path.resolve()), "sha256": _digest_file(path)} for path in inputs]
    for path, record in zip(inputs, records):
        if path.parent != current.parent:
            key = str(path.resolve())
            if key in expected and expected[key] != record["sha256"]:
                raise ValueError(f"Supplemental input changed since first use: {path}")
            continue
        if path == current:
            continue
        if path.name not in expected:
            raise ValueError(f"Unverified historical input: {path}")
        if record["sha256"] != expected[path.name]:
            raise ValueError(f"Iteration file changed since completion: {path}")
    selected = current
    if len(inputs) == 1:
        _check_feature_versions(inputs)
    else:
        selected = current.with_name(f"combined_{iteration:03d}.npz")
        with tempfile.TemporaryDirectory(dir=current.parent) as tmp:
            staged = Path(tmp) / selected.name
            result = _combine_npz_files(inputs, staged)
            if result is None or result[0] != staged or result[1] <= 0:
                raise ValueError("Expected a fresh non-empty combination")
            if any(_digest_file(p) != rec["sha256"] for p, rec in zip(inputs, records)):
                raise ValueError("Training input changed during combination")
            check_training_input(staged)
            _publish_fresh_npz(staged, selected)
    logger.info("Training %s on %s", selected.name, [p.name for p in inputs])
    return selected, {
        "inputs": records, "path": str(selected.resolve()), "sha256": _digest_file(selected),
        "iteration_sha256": records[inputs.index(current)]["sha256"],
    }


def _summarize_training_targets(npz_path: Path) -> dict[str, Any]:
    """Return compact value-target stats for probe failure diagnostics."""
    try:
        with np.load(str(npz_path), allow_pickle=True) as data:
            stats: dict[str, Any] = {}
            if "values" in data:
                values = np.asarray(data["values"], dtype=np.float32).reshape(-1)
                if values.size:
                    rounded, counts = np.unique(np.round(values, 3), return_counts=True)
                    stats["values"] = {
                        "samples": int(values.size),
                        "mean": round(float(values.mean()), 6),
                        "std": round(float(values.std()), 6),
                        "min": round(float(values.min()), 6),
                        "max": round(float(values.max()), 6),
                        "histogram": {
                            f"{float(value):.3f}": int(count)
                            for value, count in zip(rounded, counts, strict=False)
                        },
                    }
            if "values_mp" in data:
                values_mp = np.asarray(data["values_mp"], dtype=np.float32).reshape(-1)
                if values_mp.size:
                    rounded, counts = np.unique(np.round(values_mp, 3), return_counts=True)
                    stats["values_mp"] = {
                        "samples": int(values_mp.size),
                        "mean": round(float(values_mp.mean()), 6),
                        "std": round(float(values_mp.std()), 6),
                        "histogram": {
                            f"{float(value):.3f}": int(count)
                            for value, count in zip(rounded, counts, strict=False)
                        },
                    }
            return stats
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def train_model(
    npz: Path,
    out: Path,
    init: Path,
    epochs: int,
    bs: int,
    lr: float,
    train_lr_scheduler: str,
    *,
    policy_weight: float | None = None,
    value_weight: float | None = None,
    rank_dist_weight: float | None = None,
    gradient_clip_max_norm: float | None = None,
    allow_unchecked_games: bool = False,
) -> dict:
    """Train candidate. Retries with halved batch on OOM."""
    for attempt in range(3):
        b = bs // (2 ** attempt)
        cmd = [sys.executable, "-m", "app.training.train",
               "--data-path", str(npz), "--save-path", str(out),
               "--board-type", BOARD_TYPE, "--num-players", str(NUM_PLAYERS),
               "--model-version", MODEL_VERSION,
               "--feature-version", str(FEATURE_VERSION),
               "--epochs", str(epochs),
               "--batch-size", str(b), "--learning-rate", str(lr),
               "--init-weights", str(init), "--no-auto-tune-batch-size",
               "--lr-scheduler", train_lr_scheduler, "--skip-freshness-check",
               "--sampling-weights", "uniform"]
        if NUM_PLAYERS > 2:
            cmd.append("--multi-player")
        if policy_weight is not None:
            cmd.extend(["--policy-weight", str(policy_weight)])
        if value_weight is not None:
            cmd.extend(["--value-weight", str(value_weight)])
        if rank_dist_weight is not None:
            cmd.extend(["--rank-dist-weight", str(rank_dist_weight)])
        if gradient_clip_max_norm is not None:
            cmd.extend(["--gradient-clip-max-norm", str(gradient_clip_max_norm)])
        if allow_unchecked_games:
            cmd.append(OPTION)
        logger.info(
            f"  training epochs={epochs} bs={b} lr={lr} "
            f"scheduler={train_lr_scheduler} policy_w={policy_weight} "
            f"value_w={value_weight} rank_w={rank_dist_weight} "
            f"grad_clip={gradient_clip_max_norm} (attempt {attempt+1})"
        )
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        el = time.time() - t0
        if r.returncode == 0:
            info: dict[str, Any] = {
                "elapsed_s": el,
                "batch_size": b,
                "learning_rate": lr,
                "epochs": epochs,
                "scheduler": train_lr_scheduler,
                "policy_weight": policy_weight,
                "value_weight": value_weight,
                "rank_dist_weight": rank_dist_weight,
                "gradient_clip_max_norm": gradient_clip_max_norm,
            }
            for line in (r.stdout + r.stderr).split("\n"):
                if "val_loss" in line.lower():
                    info["log_line"] = line.strip()
                if "Epoch" in line and "loss" in line.lower():
                    info["last_epoch_line"] = line.strip()
            logger.info(f"  training done in {el:.0f}s")
            return info
        err = r.stderr[-800:] if r.stderr else ""
        if "CUDA out of memory" in err or "OutOfMemoryError" in err:
            logger.warning(f"  OOM at bs={b}, retrying with {b//2}")
            continue
        logger.error(f"  training failed (exit {r.returncode}): {err[-300:]}")
        return {"error": err[-500:]}
    logger.error("  training failed after 3 OOM retries")
    return {"error": "CUDA out of memory after 3 retries"}


def evaluate(cand: str, best: str, n_games: int, budget: int,
             tracker: QualityGateTracker | None = None) -> dict:
    """Head-to-head: candidate vs best, rotating the candidate seat fairly.

    If *tracker* is provided, records the candidate's moves and value head
    outputs for the model quality gate (behavioral diversity + value health).
    """
    env = _make_env()
    cw, bw, dr, t0 = 0, 0, 0, time.time()
    for i in range(n_games):
        gseed = 42_000 + i * 7919
        num_p = env.num_players if hasattr(env, "num_players") else 2
        ais = {}
        candidate_player = (i % num_p) + 1
        for p in range(1, num_p + 1):
            model = cand if p == candidate_player else best
            ais[p] = _make_ai(p, model, budget)
        for p, ai in ais.items():
            if hasattr(ai, "reset_for_new_game"):
                ai.reset_for_new_game(rng_seed=(gseed + p * 97_911) & 0xFFFFFFFF)
        state, mc = env.reset(seed=gseed), 0
        cand_move_num = 0  # per-game move counter for candidate only
        while state.game_status == GameStatus.ACTIVE and mc < MAX_MOVES:
            c = state.current_player
            if c not in ais:
                break  # unexpected player index
            ais[c].player_number = c
            legal = env.legal_moves()
            if not legal:
                break
            mv = ais[c].select_move(state)
            if mv is None:
                break
            if mv not in legal:
                mv = legal[random.randint(0, len(legal) - 1)]
            # Track candidate moves for the quality gate
            if tracker is not None and c == candidate_player:
                root_value = None
                stats = getattr(ais[c], "_last_search_stats", None)
                if isinstance(stats, dict):
                    root_value = stats.get("root_value")
                tracker.record_move(i, cand_move_num, mv, legal,
                                    root_value=root_value)
                cand_move_num += 1
            state, _, done, _ = env.step(mv)
            mc += 1
            if done:
                break
        if tracker is not None:
            tracker.finish_game(i)
        w = state.winner if state.game_status == GameStatus.COMPLETED else None
        if w is None:
            dr += 1
        elif w == candidate_player:
            cw += 1
        else:
            bw += 1
        if tracker is not None:
            tracker.record_game_outcome(
                i, candidate_player, w == candidate_player,
            )
        if (i + 1) % max(1, n_games // 5) == 0:
            logger.info(f"  eval {i+1}/{n_games} cand={cw} best={bw} draws={dr}")
    el = time.time() - t0
    dec = cw + bw
    wr = cw / dec if dec > 0 else 0.5
    logger.info(f"  eval done: cand {cw}-{bw} best (wr={wr:.1%}, {dr} draws, {el:.0f}s)")
    return {"candidate_wins": cw, "best_wins": bw, "draws": dr,
            "win_rate": wr, "elapsed_s": el}


# ---------------------------------------------------------------------------
# Staged Evaluation: play games in batches, exit early on clear wins/losses
# ---------------------------------------------------------------------------
# Stage 1 (50 games):  promote if >60%, reject if <42%, else continue
# Stage 2 (100 total): promote if >56%, reject if <46%, else continue
# Stage 3 (200 total): promote if >53%, reject if <48%, else continue
# Stage 4 (400 total): promote if >50%, reject otherwise
#
# Detects true 53% models 83% of the time (vs 50% with old 50-game eval).
# Clear wins/losses resolve in 50 games.

_EVAL_STAGES_2P = [
    # (cumulative_games, promote_threshold, reject_threshold)
    (50,  0.60, 0.42),
    (100, 0.56, 0.46),
    (200, 0.53, 0.48),
    (400, 0.501, 0.0),  # final: any improvement promotes
]
# Multiplayer evaluation: candidate plays 1 seat vs (N-1) copies of best.
# Random baseline is 1/N, not 50%.  Lower thresholds accordingly.
# 3-player: random WR ≈ 33%, so 42-45% is a meaningful improvement.
_EVAL_STAGES_3P = [
    (50,  0.45, 0.25),
    (100, 0.42, 0.28),
    (200, 0.39, 0.31),
    (400, 0.341, 0.0),  # beat random (33%) = real improvement in 1-vs-2
]
# 4-player: random WR ≈ 25%, so 35-38% is a meaningful improvement.
_EVAL_STAGES_4P = [
    (50,  0.45, 0.22),
    (100, 0.42, 0.25),
    (200, 0.38, 0.28),
    (400, 0.334, 0.0),  # beat random chance = promote
]

AUTO_PLATEAU_RELAX_PROMOTE_THRESHOLD = 0.52
AUTO_PLATEAU_RELAX_ITERATIONS = 3


def _get_eval_stages() -> list:
    if NUM_PLAYERS == 3:
        return _EVAL_STAGES_3P
    elif NUM_PLAYERS >= 4:
        return _EVAL_STAGES_4P
    return _EVAL_STAGES_2P


def _cap_promote_thresholds(eval_stages: list, cap: float | None) -> list:
    """Return eval stages with promotion thresholds capped for plateau recovery."""
    if cap is None:
        return eval_stages
    return [(games, min(promote_thr, cap), reject_thr)
            for games, promote_thr, reject_thr in eval_stages]


def staged_evaluate(
    cand: str, best: str, budget: int,
    *, tracker: "QualityGateTracker | None" = None,
    promote_threshold_cap: float | None = None,
    checkpoint_path: Path | None = None,
    keep_checkpoint: bool = False,
) -> dict:
    """Staged head-to-head evaluation with early exit.

    Plays games in batches. After each batch, checks if the result is
    decisive enough to promote or reject early. This saves GPU time on
    clear wins/losses while giving marginal improvements up to 400 games
    of evidence.

    When ``checkpoint_path`` is provided, per-game progress and quality-gate
    tracker state are persisted after every game. On restart, new checkpoints
    restore both outcome counts and move-level tracker state. Legacy
    checkpoints that predate tracker persistence still resume outcome counts,
    but mark move/value tracking partial so incomplete quality samples cannot
    block promotion as full-evaluation evidence.
    """
    eval_stages = _get_eval_stages()
    eval_stages = _cap_promote_thresholds(eval_stages, promote_threshold_cap)
    env = _make_env()
    cw, bw, dr = 0, 0, 0
    t0 = time.time()
    games_played = 0
    decision = None
    decision_stage = 0
    seat_outcomes: list[dict[str, Any]] = []

    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = json.loads(checkpoint_path.read_text())
        names = ("candidate_wins", "best_wins", "draws", "games_played")
        if not isinstance(ckpt, dict) or any(
            type(ckpt.get(key)) is not int or ckpt[key] < 0 for key in names
        ):
            raise ValueError("Invalid evaluation checkpoint counts")
        cw, bw, dr, games_played = (ckpt[k] for k in names)
        if cw + bw + dr != games_played or games_played > eval_stages[-1][0]:
            raise ValueError("Inconsistent evaluation checkpoint counts")
        seat_outcomes = list(ckpt.get("seat_outcomes", []))
        logger.info(
            f"  eval resume: {games_played} games already played "
            f"(cand={cw} best={bw} draws={dr})"
        )
        if tracker is not None:
            tracker_restored = False
            tracker_state = ckpt.get("tracker_state")
            if isinstance(tracker_state, dict):
                try:
                    tracker.load_checkpoint(tracker_state)
                    tracker_restored = True
                except (TypeError, ValueError) as exc:
                    logger.warning(
                        "  eval checkpoint tracker state invalid; "
                        "using outcome-only resume: %s",
                        exc,
                    )
            if not tracker_restored:
                tracker.mark_move_tracking_partial(
                    "legacy eval checkpoint without quality tracker state"
                )
                for so in seat_outcomes:
                    try:
                        tracker.record_game_outcome(
                            int(so["i"]),
                            int(so["candidate_player"]),
                            bool(so["won"]),
                        )
                    except (KeyError, TypeError, ValueError):
                        continue

    def _save_eval_checkpoint() -> None:
        if checkpoint_path is None:
            return
        try:
            payload = {
                "candidate_wins": cw,
                "best_wins": bw,
                "draws": dr,
                "games_played": games_played,
                "seat_outcomes": seat_outcomes,
            }
            if tracker is not None:
                payload["tracker_state"] = tracker.to_checkpoint()
            tmp = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
            tmp.write_text(json.dumps(payload))
            tmp.replace(checkpoint_path)
        except OSError:
            pass

    for stage_idx, (target_games, promote_thr, reject_thr) in enumerate(eval_stages):
        # Counts beyond a boundary do not describe that earlier stage.
        # At equality the loop body is empty and the ordinary gate runs once.
        if games_played > target_games:
            continue
        for i in range(games_played, target_games):
            gseed = 42_000 + i * 7919
            num_p = env.num_players if hasattr(env, "num_players") else 2
            ais = {}
            candidate_player = (i % num_p) + 1
            for p in range(1, num_p + 1):
                model = cand if p == candidate_player else best
                ais[p] = _make_ai(p, model, budget)
            for p, ai in ais.items():
                if hasattr(ai, "reset_for_new_game"):
                    ai.reset_for_new_game(rng_seed=(gseed + p * 97_911) & 0xFFFFFFFF)
            state, mc = env.reset(seed=gseed), 0
            cand_move_num = 0
            while state.game_status == GameStatus.ACTIVE and mc < MAX_MOVES:
                c = state.current_player
                if c not in ais:
                    break
                ais[c].player_number = c
                legal = env.legal_moves()
                if not legal:
                    break
                mv = ais[c].select_move(state)
                if mv is None:
                    break
                if mv not in legal:
                    mv = legal[random.randint(0, len(legal) - 1)]
                if tracker is not None and c == candidate_player:
                    root_value = None
                    stats = getattr(ais[c], "_last_search_stats", None)
                    if isinstance(stats, dict):
                        root_value = stats.get("root_value")
                    tracker.record_move(i, cand_move_num, mv, legal,
                                        root_value=root_value)
                    cand_move_num += 1
                state, _, done, _ = env.step(mv)
                mc += 1
                if done:
                    break
            if tracker is not None:
                tracker.finish_game(i)
            w = state.winner if state.game_status == GameStatus.COMPLETED else None
            if w is None:
                dr += 1
            elif w == candidate_player:
                cw += 1
            else:
                bw += 1
            won = (w == candidate_player)
            if tracker is not None:
                tracker.record_game_outcome(i, candidate_player, won)
            seat_outcomes.append({"i": i, "candidate_player": candidate_player, "won": won})
            games_played += 1
            _save_eval_checkpoint()

        # Check stage thresholds
        dec = cw + bw
        wr = cw / dec if dec > 0 else 0.5
        logger.info(f"  eval stage {stage_idx+1}: {games_played} games, "
                     f"cand={cw} best={bw} wr={wr:.1%}")

        if wr >= promote_thr:
            decision = "promote"
            decision_stage = stage_idx + 1
            break
        elif wr <= reject_thr:
            decision = "reject"
            decision_stage = stage_idx + 1
            break

    if decision is None:
        # Reached final stage without early exit
        decision = "reject"
        decision_stage = len(eval_stages)

    # Decision reached — drop the resume checkpoint so the next iteration
    # starts clean. Leave it on disk if we somehow exited without a decision
    # (should never happen, but fail-safe: file will be overwritten next run).
    if checkpoint_path is not None and decision is not None and not keep_checkpoint:
        try:
            checkpoint_path.unlink(missing_ok=True)
        except OSError:
            pass

    el = time.time() - t0
    dec = cw + bw
    wr = cw / dec if dec > 0 else 0.5
    logger.info(f"  eval done: cand {cw}-{bw} best (wr={wr:.1%}, "
                 f"{dr} draws, {el:.0f}s, stage {decision_stage}/{len(eval_stages)})")
    result = {
        "candidate_wins": cw, "best_wins": bw, "draws": dr,
        "win_rate": wr, "elapsed_s": el,
        "games_played": games_played,
        "decision": decision,
        "decision_stage": decision_stage,
    }
    if promote_threshold_cap is not None:
        result["promote_threshold_cap"] = promote_threshold_cap
    return result


S3_HEARTBEAT_BUCKET = "s3://ringrift-models-20251214/consolidated/heartbeats"


def _push_heartbeat_s3(
    node_id: str,
    config_key: str,
    iteration: int,
    elo: float,
    promos: int,
    data_quality_score: float | None = None,
    *,
    stage: str = "iteration_done",
    experiment_params: dict | None = None,
) -> None:
    """Push a <1KB heartbeat JSON to S3 for coordinator fleet monitoring.

    Best-effort: never blocks training on S3 failure.
    """
    heartbeat = {
        "node_id": node_id,
        "config_key": config_key,
        "iteration": iteration,
        "estimated_elo": elo,
        "promotions": promos,
        "timestamp": time.time(),
        "data_quality_score": data_quality_score,
        "stage": stage,
    }
    if experiment_params:
        heartbeat.update(experiment_params)
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as f:
            json.dump(heartbeat, f)
        subprocess.run(
            ["aws", "s3", "cp", tmp, f"{S3_HEARTBEAT_BUCKET}/{node_id}.json"],
            timeout=30,
            capture_output=True,
        )
    except Exception:
        pass  # Best-effort, don't block training
    finally:
        if tmp:
            try:
                os.unlink(tmp)
            except OSError:
                pass


def _git_revision() -> str:
    """Exported sources can have Git available without a checkout."""
    try:
        result = subprocess.run(
            ["git", "-C", str(SCRIPT_DIR.parent), "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 and result.stdout.strip() else "unknown"


def main() -> None:
    global BOARD_TYPE, BOARD_ENUM, NUM_PLAYERS, MODEL_VERSION, FEATURE_VERSION

    ap = argparse.ArgumentParser(description="Minimal AlphaZero loop")
    ap.add_argument("--model", required=True, help="Starting model checkpoint")
    ap.add_argument("--board-type", type=str, default="hex8",
                    choices=list(BOARD_TYPE_MAP.keys()),
                    help="Board type (default: hex8)")
    ap.add_argument("--num-players", type=int, default=2, choices=[2, 3, 4])
    ap.add_argument("--model-version", type=str, default="v2",
                    choices=["v2", "v3", "v4", "v5-heavy"],
                    help="Neural network architecture version (default: v2)")
    ap.add_argument("--feature-version", type=int, default=2, choices=[1, 2, 3],
                    help="Hex encoder feature version (default: 2; set 3 to disable "
                         "placement-validity shortcut for v5-heavy/v4 retries, see c790d339f)")
    ap.add_argument(
        "--profile",
        type=str,
        default="auto",
        choices=["auto", "standard", "large-board"],
        help="Loop preset profile (default: auto)",
    )
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--games-per-iter", type=int, default=None)
    ap.add_argument("--eval-games", type=int, default=None)
    ap.add_argument("--budget", type=int, default=None,
                    help="MCTS sims for both selfplay and eval (default from profile)")
    ap.add_argument("--selfplay-budget", type=int, default=None,
                    help="MCTS sims for selfplay only (overrides --budget for selfplay)")
    ap.add_argument("--eval-budget", type=int, default=None,
                    help="MCTS sims for eval only (overrides --budget for eval)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-schedule", type=str, default="sqrt_decay",
                    choices=["sqrt_decay", "fixed"],
                    help="Loop-level LR schedule: sqrt_decay (lr/sqrt(iter)) or fixed")
    ap.add_argument("--train-lr-scheduler", type=str, default="auto",
                    choices=["auto", "none", "cosine", "step", "plateau", "warmrestart"],
                    help="Epoch LR scheduler for app.training.train "
                         "(auto=none for fixed loop LR, cosine otherwise)")
    ap.add_argument("--lr-floor", type=float, default=1e-5,
                    help="Minimum LR for sqrt_decay schedule (default: 1e-5)")
    ap.add_argument("--policy-weight", type=float, default=None,
                    help="Optional policy loss weight passed to app.training.train")
    ap.add_argument("--value-weight", type=float, default=None,
                    help="Optional value loss weight passed to app.training.train")
    ap.add_argument("--rank-dist-weight", type=float, default=None,
                    help="Optional rank-distribution loss weight passed to app.training.train")
    ap.add_argument("--gradient-clip-max-norm", type=float, default=None,
                    help="Optional gradient clip max norm passed to app.training.train")
    ap.add_argument("--train-window", type=int, default=10,
                    help="Number of recent iterations to combine for training data (default: 10)")
    ap.add_argument("--promote-threshold", type=float, default=0.55)
    ap.add_argument("--selfplay-randomness", type=float, default=0.25,
                    help="Exploration noise for selfplay (0=deterministic, 0.25=default)")
    ap.add_argument("--work-dir", type=str, default="data/minimal_loop")
    ap.add_argument(
        "--supplemental-data-dir",
        type=str,
        default="",
        help="Optional directory of supplemental NPZ shards to merge at train time",
    )
    ap.add_argument("--log-file", type=str, default=None)
    ap.add_argument("--node-id", type=str, default=None,
                    help="Node identifier for fleet heartbeats (default: hostname)")
    ap.add_argument("--skip-quality-check", action="store_true",
                    help="Skip data quality sentinel check before training")
    ap.add_argument("--skip-probes", action="store_true",
                    help="Skip training effectiveness probes after training")
    ap.add_argument("--skip-quality-gate", action="store_true",
                    help="Skip model quality gate (behavioral diversity + value health) after evaluation")
    ap.add_argument(
        "--auto-plateau-relax",
        action="store_true",
        help=(
            "After PLATEAU_DETECTED, cap staged promotion thresholds at "
            "52%% for the next 3 iterations"
        ),
    )
    ap.add_argument("--no-self-heal", action="store_true",
                    help="Disable automatic recovery on circuit breaker trips")
    add_option(ap)
    ap.add_argument("--check-files", action="store_true",
                    help=f"Only see whether training would refuse a file of --work-dir (exit code {REFUSED_FILES})")
    args = ap.parse_args()
    if args.train_window < 1:
        ap.error("--train-window must be positive")

    node_id = args.node_id or socket.gethostname()

    _git_sha = _git_revision()

    def _resolve_train_lr_scheduler() -> str:
        if args.train_lr_scheduler != "auto":
            return args.train_lr_scheduler
        return "none" if args.lr_schedule == "fixed" else "cosine"

    # Set globals from CLI args
    BOARD_TYPE = args.board_type
    BOARD_ENUM = BOARD_TYPE_MAP[args.board_type]
    NUM_PLAYERS = args.num_players
    MODEL_VERSION = args.model_version
    FEATURE_VERSION = args.feature_version
    profile_info = resolve_loop_profile(
        BOARD_TYPE,
        NUM_PLAYERS,
        args.profile,
        games_per_iter=args.games_per_iter,
        eval_games=args.eval_games,
        budget=args.budget,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
    loop_settings = profile_info["settings"]
    config_key = profile_info["config_key"]
    games_per_iter = int(loop_settings["games_per_iter"])
    eval_games = int(loop_settings["eval_games"])
    budget = int(loop_settings["budget"])
    selfplay_budget = args.selfplay_budget or budget
    eval_budget = args.eval_budget or budget
    train_lr_scheduler = _resolve_train_lr_scheduler()
    epochs = int(loop_settings["epochs"])
    batch_size = int(loop_settings["batch_size"])
    train_window = args.train_window

    wdir = Path(args.work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    supplemental_data_dir = Path(args.supplemental_data_dir).expanduser() if args.supplemental_data_dir else None
    if supplemental_data_dir is not None:
        supplemental_data_dir.mkdir(parents=True, exist_ok=True)
    mdir = wdir / "models"
    mdir.mkdir(parents=True, exist_ok=True)

    best = mdir / "best.pth"
    if not best.exists():
        src = Path(args.model)
        if not src.exists():
            logger.error(f"Starting model not found: {src}")
            sys.exit(1)
        shutil.copy2(src, best)
        logger.info(f"Copied starting model -> {best}")

    logf = Path(args.log_file) if args.log_file else wdir / "metrics.jsonl"
    logf.parent.mkdir(parents=True, exist_ok=True)
    promos, elo = 0, INITIAL_ESTIMATED_ELO
    consec_failures = 0  # Circuit breaker: stop after repeated failures
    MAX_CONSEC_FAILURES = 3
    last_error = ""  # Captured for self-healing diagnostics
    last_error_stage = ""
    plateau_relax_until_iter = 0
    reset_recovery_counts()  # Fresh recovery budget for this loop run

    # Cached metrics history: read once at startup, appended to in-memory on
    # each iteration.  Fixes #84: previously the plateau detector re-read the
    # full metrics.jsonl every iteration, which is O(N^2) and has a race with
    # its own just-completed append.  Keeping history in-memory is both
    # cheaper and correct-by-construction.
    metrics_history: list[dict] = []
    expected = _adopt_legacy_prefix(wdir, logf)
    last_metrics_iter = len(expected)
    completed = set(range(1, last_metrics_iter + 1))
    logged_promos = promos
    logged_elo = elo
    history = logf.read_text()
    needs_separator = bool(history) and not history.endswith("\n")
    for line in history.splitlines():
        if not line.strip():
            continue
        # Never append over an unreadable receipt. Retain it for inspection.
        try:
            m = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"Invalid metrics record in {logf}") from exc
        if not isinstance(m, dict) or type(m.get("iteration")) is not int or m["iteration"] < 1:
            raise ValueError(f"Invalid metrics record in {logf}")
        if m["iteration"] <= last_metrics_iter:
            raise ValueError(f"Invalid metrics order in {logf}")
        metrics_history.append(m)
        it_val = m["iteration"]
        last_metrics_iter = it_val
        name = f"iter_{it_val:03d}.npz"
        # A post-training rejection excludes only this iteration. The
        # receipt still pins the earlier files that training actually read.
        completed.add(it_val)
        receipt = (m.get("training") or {}).get("training_data")
        if receipt is not None:
            _restore_input_receipts(receipt, name, expected, completed)
        if (m.get("quality_gate") or {}).get("critical"):
            completed.remove(it_val)
            expected.pop(name, None)
        relaxed_until = (m.get("plateau") or {}).get("relax_until_iteration")
        if type(relaxed_until) is int:
            plateau_relax_until_iter = max(plateau_relax_until_iter, relaxed_until)
        total_promotions = m.get("total_promotions")
        if isinstance(total_promotions, int):
            logged_promos = total_promotions
        estimated_elo = m.get("estimated_elo")
        if isinstance(estimated_elo, (int, float)):
            logged_elo = float(estimated_elo)

    promos, elo = _recompute_progress_from_metrics(metrics_history, NUM_PLAYERS)
    if metrics_history and (
        promos != logged_promos or not math.isclose(elo, logged_elo, rel_tol=0.0, abs_tol=0.05)
    ):
        logger.info(
            "Recomputed resume Elo from promotion history "
            "(logged elo=%.1f -> corrected elo=%.1f, logged promos=%d -> corrected promos=%d)",
            logged_elo,
            elo,
            logged_promos,
            promos,
        )

    # Export precedes evaluation. Leftover files do not prove completion.
    start_iter = last_metrics_iter + 1
    if metrics_history:
        last = metrics_history[-1]
        identity = (last.get("training") or {}).get("evaluation_identity")
        if identity is not None:
            parent = identity["candidate" if last["promoted"] else "best"]
            if _digest_file(best) != parent:
                raise ValueError("Best model disagrees with the last committed evaluation")

    # A deliberately skipped iteration advances the cursor but never supplies
    # training inputs or counts as a completed evaluation.
    skipped = logf.with_name(logf.name + ".skipped.json")
    if skipped.exists():
        failure = json.loads(skipped.read_text())
        if failure["iteration"] >= start_iter:
            if (failure["metrics"] != _digest_file(logf)
                    or failure["parent"] != _digest_file(best)):
                raise ValueError("Skipped iteration belongs to different run history")
            start_iter = failure["iteration"] + 1
            last_error, last_error_stage = failure["error"], failure["stage"]
            consec_failures = failure["consecutive_failures"]

    # Skipping the statistical gate cannot disable input identity checks.
    quality_history = _resume_quality_history(
        wdir, metrics_history, completed, expected, first_iteration=start_iter,
        train_window=train_window, check_quality=not args.skip_quality_check,
    )

    def record_skip(iteration: int) -> None:
        state = {
            "iteration": iteration, "metrics": _digest_file(logf), "parent": _digest_file(best),
            "error": last_error, "stage": last_error_stage, "consecutive_failures": consec_failures,
        }
        write_atomic(skipped, json.dumps(state), sync=True)

    # Before the first game, as training would refuse the files only after a whole round of games
    window = range(max(1, start_iter - train_window + 1), start_iter)
    earlier = [wdir / f"iter_{index:03d}.npz" for index in window if index in completed]
    if supplemental_data_dir is not None:
        earlier += sorted(supplemental_data_dir.glob("*.npz"))[-train_window:]
    try:
        refuse_unchecked_files(earlier, args.allow_unchecked_games)
        # export_npz always requests a labelled file, even for an otherwise unmarked window.
        _check_feature_versions(earlier, upcoming_export=True)
    except FileNotFoundError as exc:
        # Preserve the restart error for missing inputs, as in _training_inputs.
        raise ValueError(f"Expected a regular training file: {exc.filename}") from exc
    except TrainingExclusion as exc:
        logger.error(f"The loop can't go on with these files. {exc}. Or start with a new --work-dir")
        sys.exit(REFUSED_FILES)
    if args.check_files:
        logger.info("Training would accept the files that are there")
        return

    if start_iter > 1:
        logger.info(f"Resuming from iteration {start_iter} (elo={elo:.0f}, promos={promos})")

    logger.info("=" * 70)
    logger.info("MINIMAL ALPHAZERO LOOP")
    logger.info(f"  board={BOARD_TYPE} {NUM_PLAYERS}p | model={args.model}")
    logger.info(f"  profile={profile_info['profile']} config={profile_info['config_key']}")
    logger.info(f"  iters={args.iterations} games={games_per_iter} eval={eval_games}")
    logger.info(f"  selfplay_budget={selfplay_budget} eval_budget={eval_budget}")
    logger.info(
        f"  epochs={epochs} bs={batch_size} lr={args.lr} "
        f"lr_schedule={args.lr_schedule} train_lr_scheduler={train_lr_scheduler} "
        f"lr_floor={args.lr_floor}"
    )
    logger.info(f"  train_window={train_window} promote_thr={args.promote_threshold:.0%} work_dir={wdir}")
    if supplemental_data_dir is not None:
        logger.info(f"  supplemental_data_dir={supplemental_data_dir}")
    logger.info(f"  selfplay_randomness={args.selfplay_randomness}")
    transfer_hint = recommend_transfer_source(BOARD_TYPE, NUM_PLAYERS)
    if transfer_hint:
        logger.info(
            "  bootstrap_hint=%s (recommended same-board transfer init for weak/slow large-board configs)",
            transfer_hint,
        )
    logger.info("=" * 70)

    # Static experiment params — shared across heartbeats and metrics.
    # effective_lr is updated per iteration (inside loop).
    _static_exp_params = {
        "selfplay_budget": selfplay_budget,
        "eval_budget": eval_budget,
        "base_lr": args.lr,
        "lr_schedule": args.lr_schedule,
        "train_lr_scheduler": train_lr_scheduler,
        "policy_weight": args.policy_weight,
        "value_weight": args.value_weight,
        "rank_dist_weight": args.rank_dist_weight,
        "gradient_clip_max_norm": args.gradient_clip_max_norm,
        "lr_floor": args.lr_floor,
        "train_window": train_window,
        "supplemental_data_dir": str(supplemental_data_dir) if supplemental_data_dir is not None else "",
        "git_sha": _git_sha,
    }

    for it in range(start_iter, start_iter + args.iterations):
        it0 = time.time()
        logger.info(f"\n{'='*70}\nITERATION {it}/{args.iterations}\n{'='*70}")
        npath = wdir / f"iter_{it:03d}.npz"
        cpath = mdir / f"candidate_{it:03d}.pth"

        # Circuit breaker: stop wasting GPU on repeated failures
        if consec_failures >= MAX_CONSEC_FAILURES:
            if not args.no_self_heal:
                recovery = attempt_recovery(FailureContext(
                    error_message=last_error,
                    stage=last_error_stage,
                    config_key=config_key,
                    work_dir=str(wdir),
                    model_path=str(best),
                    batch_size=batch_size,
                    selfplay_randomness=args.selfplay_randomness,
                    model_version=MODEL_VERSION,
                ))
                if recovery.recovered:
                    logger.info(f"AUTO-RECOVERY: {recovery.action} - {recovery.message}")
                    # Apply adjustments from recovery
                    if "batch_size" in recovery.adjustments:
                        batch_size = recovery.adjustments["batch_size"]
                    if "selfplay_randomness" in recovery.adjustments:
                        args.selfplay_randomness = recovery.adjustments["selfplay_randomness"]
                    consec_failures = 0
                    continue
                logger.error(f"CIRCUIT BREAKER: {consec_failures} consecutive failures, "
                             f"recovery failed: {recovery.message}")
            else:
                logger.error(f"CIRCUIT BREAKER: {consec_failures} consecutive failures. "
                             f"Stopping to avoid wasting GPU. Fix the issue and restart.")
            break

        # Write progress at iteration start
        try:
            (wdir / "progress.json").write_text(json.dumps({
                "iteration": it, "stage": "selfplay_started",
                "estimated_elo": round(elo, 1),
                "total_promotions": promos,
                "games_target": games_per_iter,
                "selfplay_budget": selfplay_budget,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2) + "\n")
        except OSError:
            pass

        # 1. SELFPLAY
        # The JSONL can survive an interrupted attempt. Do not continue
        # another parent's games or export them under the new parent.
        selfplay_identity = {
            "best": _digest_file(best), "board": BOARD_TYPE, "players": NUM_PLAYERS,
            "model": MODEL_VERSION, "features": FEATURE_VERSION, "games": games_per_iter,
            "budget": selfplay_budget, "randomness": args.selfplay_randomness,
            "revision": _git_sha,
        }
        jpath = wdir / f"iter_{it:03d}_selfplay_{_resume_key(selfplay_identity)}.jsonl"
        if jpath.is_symlink() or (jpath.exists() and (not jpath.is_file() or jpath.stat().st_nlink > 1)):
            raise ValueError(f"Invalid selfplay checkpoint: {jpath}")
        logger.info(f"[1/5] Selfplay: {games_per_iter} games, budget={selfplay_budget}, "
                     f"randomness={args.selfplay_randomness}")
        sp = run_selfplay(str(best), games_per_iter, jpath, selfplay_budget,
                          randomness=args.selfplay_randomness)
        if sp["completed"] == 0:
            logger.error("No games completed, skipping")
            last_error = "No games completed in selfplay"
            last_error_stage = "selfplay"
            consec_failures += 1
            record_skip(it)
            continue
        selfplay_seat_wins = {
            seat: int(sp.get(f"p{seat}_wins", 0))
            for seat in range(1, NUM_PLAYERS + 1)
        }

        _push_heartbeat_s3(node_id, config_key, it, elo, promos,
                           stage="selfplay_done", experiment_params=_static_exp_params)

        # Update progress file after selfplay
        try:
            (wdir / "progress.json").write_text(json.dumps({
                "iteration": it, "stage": "selfplay_done",
                "selfplay_games": sp["completed"],
                "selfplay_elapsed_s": round(sp["elapsed_s"], 1),
                "estimated_elo": round(elo, 1),
                "total_promotions": promos,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2) + "\n")
        except OSError:
            pass

        # 2. EXPORT
        logger.info("[2/5] Export JSONL -> NPZ")
        # A previous attempt can have left both final names in place.
        with tempfile.TemporaryDirectory(dir=wdir) as tmp:
            staged = Path(tmp) / npath.name
            if not export_npz(jpath, staged):
                logger.error("Export failed, skipping")
                last_error = "Export JSONL to NPZ failed"
                last_error_stage = "export"
                consec_failures += 1
                record_skip(it)
                continue

            verdict = None
            if not args.skip_quality_check:
                from scripts.lib.data_quality_sentinel import HISTORY_FILENAME, check_data_quality

                # Only committed, eligible observations can inform this window.
                # Leave the historical log intact for independent investigation.
                (Path(tmp) / HISTORY_FILENAME).write_text(
                    "".join(json.dumps(fp) + "\n" for fp in quality_history[-5:])
                )
                verdict = check_data_quality(str(staged), work_dir=tmp, save_history=False)
                if verdict.critical:
                    logger.error(f"DATA QUALITY CRITICAL: {verdict.summary}")
                    last_error = verdict.summary
                    last_error_stage = "data_quality"
                    consec_failures += 1
                    record_skip(it)
                    continue
                if verdict.warnings:
                    logger.warning(f"Data quality: {verdict.summary}")
            _publish_fresh_npz(staged, npath)

        train_npz, data_receipt = _prepare_training_data(
            npath, it, train_window, completed, supplemental_data_dir, expected,
        )
        data_receipt["selfplay"] = selfplay_identity
        data_receipt["jsonl_sha256"] = _digest_file(jpath)
        # Iteration-aware LR decay: prevents catastrophic forgetting in later
        # iterations when fine-tuning from increasingly strong checkpoints.
        # Without this, small models (square8 ~3.8M params) overfit at lr=1e-4,
        # producing candidates with lower val_loss but WORSE play strength.
        if args.lr_schedule == "fixed":
            effective_lr = args.lr
        else:
            effective_lr = max(args.lr_floor, args.lr / math.sqrt(max(1, it)))
        logger.info(
            f"[3/5] Train (epochs={epochs}, bs={batch_size}, lr={effective_lr:.1e}, "
            f"scheduler={train_lr_scheduler})"
        )
        # These are observations at the trainer boundary, not a claim that
        # the child successfully restored the requested checkpoint.
        def verify_inputs() -> None:
            if (_digest_file(train_npz) != data_receipt["sha256"]
                    or _digest_file(best) != selfplay_identity["best"]
                    or _digest_file(jpath) != data_receipt["jsonl_sha256"]):
                raise ValueError("Training input or parent changed at trainer boundary")

        verify_inputs()
        data_receipt["requested_parent"] = {"path": str(best.resolve()), "sha256": selfplay_identity["best"]}
        target_stats = _summarize_training_targets(train_npz)
        with tempfile.TemporaryDirectory(dir=mdir) as tmp:
            new_candidate = Path(tmp) / cpath.name
            ti = train_model(
                train_npz,
                new_candidate,
                best,
                epochs,
                batch_size,
                effective_lr,
                train_lr_scheduler,
                policy_weight=args.policy_weight,
                value_weight=args.value_weight,
                rank_dist_weight=args.rank_dist_weight,
                gradient_clip_max_norm=args.gradient_clip_max_norm,
                allow_unchecked_games=args.allow_unchecked_games,
            )
            verify_inputs()
            if "error" not in ti:
                if (new_candidate.is_symlink() or not new_candidate.is_file()
                        or new_candidate.stat().st_size == 0 or new_candidate.stat().st_nlink > 1):
                    ti["error"] = "Trainer produced no fresh candidate"
                else:
                    with new_candidate.open("rb") as model:
                        os.fsync(model.fileno())
                    data_receipt["candidate_sha256"] = _digest_file(new_candidate)
                    new_candidate.replace(cpath)
        ti["target_stats"] = target_stats
        ti["training_data"] = data_receipt
        if "error" in ti or not cpath.is_file():
            logger.error(
                "Training failed; halting loop to avoid another selfplay "
                "iteration against unchanged best weights"
            )
            last_error = ti.get("error", "") or "Training produced no output"
            last_error_stage = "training"
            consec_failures += 1
            try:
                (wdir / "progress.json").write_text(json.dumps({
                    "iteration": it,
                    "stage": "training_failed",
                    "error": last_error,
                    "consecutive_failures": consec_failures,
                    "estimated_elo": round(elo, 1),
                    "total_promotions": promos,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                }, indent=2) + "\n")
            except OSError:
                pass
            break

        training_exp_params = {**_static_exp_params, "effective_lr": effective_lr}

        # Training succeeded — reset circuit breaker
        consec_failures = 0
        _push_heartbeat_s3(node_id, config_key, it, elo, promos,
                           stage="training_done", experiment_params=training_exp_params)

        # Update progress file after training
        try:
            (wdir / "progress.json").write_text(json.dumps({
                "iteration": it, "stage": "training_done",
                "training_elapsed_s": round(ti.get("elapsed_s", 0), 1),
                "estimated_elo": round(elo, 1),
                "total_promotions": promos,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2) + "\n")
        except OSError:
            pass

        # 3.5 PROBE: Verify training actually worked
        if not args.skip_probes:
            probe = run_training_probes(
                str(cpath), str(best), ti, BOARD_ENUM, NUM_PLAYERS, eval_budget,
                model_version=MODEL_VERSION,
                feature_version=FEATURE_VERSION,
            )
            if probe.critical:
                logger.error(f"TRAINING PROBE FAILED: {probe.summary}")
                logger.error("TRAINING PROBE DETAILS: %s", json.dumps(probe.details, sort_keys=True))
                last_error = probe.summary
                last_error_stage = "probe"
                consec_failures += 1
                record_skip(it)
                continue
            elif probe.warnings:
                logger.warning(f"Training probe warnings: {probe.summary}")
                logger.warning("Training probe details: %s", json.dumps(probe.details, sort_keys=True))
            else:
                logger.info(f"  probes passed ({probe.elapsed_s:.1f}s)")

        # 4. EVALUATE — staged evaluation with early exit for clear wins/losses
        logger.info(f"[4/5] Evaluate (staged, up to 400 games, budget={eval_budget})")

        # Update progress before evaluation (the longest stage)
        try:
            (wdir / "progress.json").write_text(json.dumps({
                "iteration": it, "stage": "evaluation_started",
                "estimated_elo": round(elo, 1),
                "total_promotions": promos,
                "eval_budget": eval_budget,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2) + "\n")
        except OSError:
            pass
        qg_tracker = None if args.skip_quality_gate else QualityGateTracker()
        if qg_tracker is not None:
            qg_tracker.set_selfplay_baseline(selfplay_seat_wins)
        relax_active = args.auto_plateau_relax and it <= plateau_relax_until_iter
        promote_threshold_cap = (
            AUTO_PLATEAU_RELAX_PROMOTE_THRESHOLD if relax_active else None
        )
        if relax_active:
            logger.warning(
                "PLATEAU_RELAX_ACTIVE config=%s iter=%d through_iter=%d "
                "promote_threshold_cap=%.0f%%",
                config_key,
                it,
                plateau_relax_until_iter,
                AUTO_PLATEAU_RELAX_PROMOTE_THRESHOLD * 100,
            )
        # Iteration alone cannot identify a retrained candidate or its opponent.
        # Preserve unrelated and legacy checkpoints without applying their wins.
        identity = {
            "candidate": _digest_file(cpath), "best": _digest_file(best),
            "board": BOARD_TYPE, "players": NUM_PLAYERS, "model": MODEL_VERSION,
            "features": FEATURE_VERSION, "budget": eval_budget,
            "stages": _cap_promote_thresholds(_get_eval_stages(), promote_threshold_cap),
            "quality": not args.skip_quality_gate, "seat_wins": selfplay_seat_wins,
            "revision": _git_sha,
        }
        def verify_models() -> None:
            if (_digest_file(cpath) != data_receipt["candidate_sha256"]
                    or _digest_file(best) != selfplay_identity["best"]):
                raise ValueError("Candidate or parent changed during evaluation")

        verify_models()
        eval_ckpt_path = wdir / f"iter_{it:03d}_eval_{_resume_key(identity)}.json"
        ti["evaluation_identity"] = identity
        ev = staged_evaluate(str(cpath), str(best), eval_budget,
                             tracker=qg_tracker,
                             promote_threshold_cap=promote_threshold_cap,
                             checkpoint_path=eval_ckpt_path, keep_checkpoint=True)

        # 4.5 MODEL QUALITY GATE — reject degenerate candidates before promotion
        quality_blocked = False
        quality_gate_record: dict[str, Any] | None = None
        if qg_tracker is not None:
            quality = check_model_quality(qg_tracker)
            if quality.critical:
                logger.error(f"MODEL QUALITY GATE: {quality.summary}")
                quality_blocked = True
            elif quality.warnings:
                logger.warning(f"Quality gate warnings: {quality.summary}")
            else:
                logger.info(f"  quality gate passed")
            # Fold the full verdict into metrics so downstream consumers
            # (refresh_experiment_status.py, plateau detector, eval evidence
            # dashboards) can see per-seat WR and other diagnostics without
            # having to re-derive them from logs.  Attempt JSON round-trip to
            # guard against any non-serializable debug payload leaking in.
            try:
                raw_record = {
                    "passed": bool(quality.passed),
                    "critical": bool(quality.critical),
                    "warnings": list(quality.warnings),
                    "summary": str(quality.summary),
                    "details": dict(quality.details),
                }
                quality_gate_record = json.loads(json.dumps(raw_record, default=str))
            except (TypeError, ValueError) as exc:
                logger.debug("quality gate serialization skipped: %s", exc)
                quality_gate_record = {
                    "passed": bool(quality.passed),
                    "critical": bool(quality.critical),
                    "warnings": list(quality.warnings),
                }

        # 5. PROMOTE / REJECT — decision comes from staged evaluation
        wr = ev["win_rate"]
        verify_models()
        promoted = ev.get("decision") == "promote" and not quality_blocked
        if promoted:
            promos += 1
            eg = 0.0 if _has_no_decisive_games(ev) else _promotion_elo_delta(wr, NUM_PLAYERS)
            elo += eg
            logger.info(f"[5/5] PROMOTED (wr={wr:.1%}, +{eg:.0f} -> ~{elo:.0f} Elo)")
        else:
            logger.info(f"[5/5] REJECTED (wr={wr:.1%}, need {args.promote_threshold:.0%})")

        iel = time.time() - it0
        # Experiment params for metrics and heartbeats
        exp_params = training_exp_params
        metrics = {
            "iteration": it, "timestamp": datetime.now(timezone.utc).isoformat(),
            "selfplay": sp, "training": {k: v for k, v in ti.items() if k != "log_line"},
            "evaluation": ev, "promoted": promoted, "estimated_elo": round(elo, 1),
            "total_promotions": promos, "iteration_time_s": round(iel, 1),
            **exp_params,
        }
        if verdict is not None:
            metrics["data_quality_fingerprint"] = asdict(verdict.fingerprint)
        if quality_gate_record is not None:
            metrics["quality_gate"] = quality_gate_record

        # Plateau detection (A2 / plan #79). Diagnostic by default; when the
        # explicit opt-in flag is set, a detected plateau arms relaxed staged
        # promotion thresholds for the next three iterations.
        # #84 fix: use the in-memory metrics_history list rather than
        # re-reading metrics.jsonl from disk — same detection behaviour but
        # O(1) per iteration and no partial-read race with the append below.
        if it % 10 == 0:
            try:
                plateau = detect_plateau([*metrics_history, metrics])
                metrics["plateau"] = {
                    "detected": plateau.detected,
                    "recent_rejection_rate": plateau.recent_rejection_rate,
                    "iterations_since_promotion": plateau.iterations_since_promotion,
                    "window_size": plateau.window_size,
                    "total_iterations": plateau.total_iterations,
                    "last_promoted_iteration": plateau.last_promoted_iteration,
                    "reason": plateau.reason,
                    "auto_relax_enabled": args.auto_plateau_relax,
                }
                if plateau.detected:
                    logger.warning(
                        "%s config=%s iter=%d last_promoted=%s total_iters=%d",
                        plateau.reason,
                        config_key,
                        it,
                        plateau.last_promoted_iteration,
                        plateau.total_iterations,
                    )
                    if args.auto_plateau_relax:
                        plateau_relax_until_iter = max(
                            plateau_relax_until_iter,
                            it + AUTO_PLATEAU_RELAX_ITERATIONS,
                        )
                        metrics["plateau"]["relax_until_iteration"] = plateau_relax_until_iter
                        logger.warning(
                            "PLATEAU_RELAX_ARMED config=%s active_iters=%d-%d "
                            "promote_threshold_cap=%.0f%%",
                            config_key,
                            it + 1,
                            plateau_relax_until_iter,
                            AUTO_PLATEAU_RELAX_PROMOTE_THRESHOLD * 100,
                        )
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                logger.debug("plateau detector skipped: %s", exc)

        with open(logf, "a") as f:
            if needs_separator:
                f.write("\n")
                needs_separator = False
            f.write(json.dumps(metrics) + "\n")
            f.flush()
            os.fsync(f.fileno())

        # Commit the decision before replacing the parent. A crash between
        # these operations fails the parent digest check on the next start.
        if promoted:
            with cpath.open("rb") as src, atomic_write(best, mode="wb", sync=True) as dst:
                shutil.copyfileobj(src, dst)
                dst.flush()
                if _digest_file(Path(dst.name)) != data_receipt["candidate_sha256"]:
                    raise ValueError("Candidate changed during promotion")
        eval_ckpt_path.unlink(missing_ok=True)
        skipped.unlink(missing_ok=True)
        if verdict is not None and not quality_blocked:
            from scripts.lib.data_quality_sentinel import _save_fingerprint

            _save_fingerprint(str(wdir), verdict.fingerprint)
            quality_history.append(metrics["data_quality_fingerprint"])

        # Keep the in-memory metrics cache in lockstep with metrics.jsonl so
        # the next plateau detection (every 10 iterations) sees this entry
        # without a disk re-read.
        metrics_history.append(metrics)
        for item in data_receipt["inputs"]:
            used = Path(item["path"])
            if used.parent != npath.parent.resolve():
                expected[str(used.resolve())] = item["sha256"]
        if not quality_blocked:
            completed.add(it)
            expected[npath.name] = data_receipt["iteration_sha256"]

        # Write a human-readable progress file so observers don't need to parse JSONL
        try:
            progress = wdir / "progress.json"
            progress.write_text(json.dumps({
                "iteration": it,
                "stage": "complete",
                "estimated_elo": round(elo, 1),
                "total_promotions": promos,
                "last_decision": ev.get("decision"),
                "last_win_rate": ev.get("win_rate"),
                "iteration_time_s": round(iel, 1),
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }, indent=2) + "\n")
        except OSError:
            pass
        logger.info(f"  iter {it} done in {iel/60:.1f}min | elo~{elo:.0f} | promos={promos}/{it}")

        # Push S3 heartbeat for fleet health monitoring (best-effort)
        _push_heartbeat_s3(node_id, config_key, it, elo, promos,
                           experiment_params=exp_params)

        try:
            jpath.unlink()  # cleanup JSONL, keep NPZ
        except OSError:
            pass

    logger.info(f"\n{'='*70}\nLOOP COMPLETE\n{'='*70}")
    logger.info(f"  iterations={args.iterations} promotions={promos} elo~{elo:.0f}")
    logger.info(f"  best_model={best}  metrics={logf}")


def _cli() -> None:
    try:
        main()
    except _FeatureVersionError as exc:
        # A file produced or added after preflight can also be incompatible.
        logger.error("Refusing training files: %s", exc)
        sys.exit(REFUSED_FILES)


if __name__ == "__main__":
    _cli()
