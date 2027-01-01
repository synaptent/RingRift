#!/usr/bin/env python3
"""Clean up phantom Elo entries - models that exist in the database but not as files.

This script identifies and optionally removes Elo entries for models that:
1. Have a model_path in the database but the actual model file doesn't exist
2. Have player count mismatch (e.g., 4-player model registered as 2-player)

Usage:
    # Dry run (default) - show phantom entries without deleting
    python scripts/cleanup_phantom_elo_entries.py

    # Filter by config
    python scripts/cleanup_phantom_elo_entries.py --config square8_2p

    # Actually delete phantom entries
    python scripts/cleanup_phantom_elo_entries.py --execute

    # Check cluster nodes too (slower but more thorough)
    python scripts/cleanup_phantom_elo_entries.py --cluster-check

    # Check OWC backup drive on mac-studio (requires SSH access)
    python scripts/cleanup_phantom_elo_entries.py --owc-check

    # Validate player count in model files
    python scripts/cleanup_phantom_elo_entries.py --validate-players
"""
from __future__ import annotations

import argparse
import json
import logging
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config.cluster_config import get_cluster_nodes
from app.coordination.config_key import parse_config_key_tuple
from app.training.elo_match_layout import PLAYER_COLUMNS, get_participants, match_columns
from app.utils.sqlite_utils import backup_sqlite, open_readonly_sqlite
from app.utils.torch_utils import safe_load_checkpoint

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Baselines that don't have model files (they're built-in AI types)
BASELINE_PREFIXES = [
    "baseline_random",
    "baseline_heuristic",
    "none:random",
    "none:heuristic",
    "random",
    "heuristic",
    "tier1_",
    "tier2_",
    "tier3_",
    "d1",
    "d2",
    "d3",
    "d4",
    "d5",
]

# Directories to search for models
MODEL_DIRS = [
    Path("models"),
    Path("models_essential"),
    Path("models/recovered_high_elo"),
    Path("backups/models"),
    Path("data/models"),
]

# OWC backup configuration (mac-studio)
OWC_CONFIG = {
    "host": "100.107.168.125",
    "user": "armand",
    "base_path": "/Volumes/RingRift-Data",
    "model_dirs": [
        "canonical_models",
        "model_checkpoints",
        "trained_models",
        "model_registry",
    ],
}


def is_baseline(participant_id: str) -> bool:
    """Check if participant is a baseline AI (doesn't need model file)."""
    pid_lower = participant_id.lower()
    for prefix in BASELINE_PREFIXES:
        if pid_lower.startswith(prefix.lower()):
            return True
    if "random" in pid_lower or "heuristic" in pid_lower:
        return True
    return False


def find_model_locally(model_path: str | None, participant_id: str) -> bool:
    """Check if model exists locally."""
    if not model_path:
        return False

    path = Path(model_path)

    # Check absolute path
    if path.is_absolute() and path.exists():
        return True

    # Check relative paths in known directories
    for model_dir in MODEL_DIRS:
        # Try as-is
        candidate = model_dir / path
        if candidate.exists():
            return True
        # Try just the filename
        candidate = model_dir / path.name
        if candidate.exists():
            return True

    # Check cwd
    if path.exists():
        return True

    # Try to find by participant_id pattern
    for model_dir in MODEL_DIRS:
        if not model_dir.exists():
            continue
        for pattern in [f"*{participant_id}*", f"*{participant_id.split('_')[0]}*"]:
            matches = list(model_dir.glob(pattern))
            if matches:
                return True

    return False


def check_model_on_cluster(model_path: str, nodes: list) -> str | None:
    """Check if model exists on any cluster node. Returns node name if found."""
    if not model_path:
        return None

    path = Path(model_path)
    remote_paths = [
        f"~/ringrift/ai-service/models/{path.name}",
        f"/workspace/ringrift/ai-service/models/{path.name}",
        f"/root/ringrift/ai-service/models/{path.name}",
        str(model_path),
    ]

    for node in nodes:
        ssh_host = node.ssh_host or node.tailscale_ip
        if not ssh_host:
            continue

        for remote_path in remote_paths:
            try:
                result = subprocess.run(
                    ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no",
                     f"{node.ssh_user}@{ssh_host}", f"test -f {remote_path}"],
                    capture_output=True,
                    timeout=10,
                )
                if result.returncode == 0:
                    return node.name
            except (subprocess.TimeoutExpired, Exception):
                continue

    return None


def find_model_by_participant_id(participant_id: str) -> bool:
    """Try to find a model file based on participant ID pattern."""
    # Common model file patterns to try
    patterns = [
        f"{participant_id}.pth",
        f"{participant_id}.pt",
        f"*{participant_id}*.pth",
        f"*{participant_id}*.pt",
    ]

    for model_dir in MODEL_DIRS:
        if not model_dir.exists():
            continue

        for pattern in patterns:
            matches = list(model_dir.glob(pattern))
            if matches:
                return True

    # For nn_baseline patterns, check if they might be temporary training artifacts
    # that were never saved (common cause of phantoms)
    return False


def check_model_on_owc(model_path: str, participant_id: str) -> tuple[bool, str | None]:
    """Check if model exists on OWC backup drive.

    Returns (found, path) tuple.
    """
    if not model_path:
        return False, None

    path = Path(model_path)
    patterns_to_check = [
        path.name,
        f"{participant_id}.pth",
        f"*{participant_id}*.pth",
    ]

    for owc_dir in OWC_CONFIG["model_dirs"]:
        for pattern in patterns_to_check:
            remote_path = f"{OWC_CONFIG['base_path']}/{owc_dir}/{pattern}"
            try:
                # Use find for glob patterns, test -f for exact paths
                if "*" in pattern:
                    cmd = f"find {OWC_CONFIG['base_path']}/{owc_dir} -name '{pattern}' -type f | head -1"
                else:
                    cmd = f"test -f '{remote_path}' && echo '{remote_path}'"

                result = subprocess.run(
                    ["ssh", "-o", "ConnectTimeout=5", "-o", "StrictHostKeyChecking=no",
                     f"{OWC_CONFIG['user']}@{OWC_CONFIG['host']}", cmd],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if result.returncode == 0 and result.stdout.strip():
                    return True, result.stdout.strip()
            except (subprocess.TimeoutExpired, Exception) as e:
                logger.debug(f"OWC check failed for {pattern}: {e}")
                continue

    return False, None


def validate_model_player_count(model_path: str, expected_players: int) -> tuple[bool, int | None]:
    """Validate that a model file has the expected player count.

    Returns (is_valid, actual_players) tuple.
    """
    try:
        import torch
        path = Path(model_path)

        if not path.exists():
            return True, None  # Can't validate non-existent files

        checkpoint = safe_load_checkpoint(path, map_location="cpu", warn_on_unsafe=False)

        # Try to get num_players from metadata
        actual_players = checkpoint.get("num_players")

        if actual_players is None:
            # Infer from value head shape
            state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict", checkpoint))
            if isinstance(state_dict, dict):
                for key in ["value_fc2.weight", "value_head.fc2.weight"]:
                    if key in state_dict:
                        actual_players = state_dict[key].shape[0]
                        break

        if actual_players is None:
            logger.debug(f"Could not determine player count for {model_path}")
            return True, None  # Can't determine, assume valid

        return actual_players == expected_players, actual_players

    except Exception as e:
        logger.debug(f"Could not validate player count for {model_path}: {e}")
        return True, None  # Assume valid on error


def validate_remote_model_player_count(
    remote_path: str, expected_players: int, host: str, user: str
) -> tuple[bool, int | None]:
    """Validate player count of a remote model via SSH.

    Returns (is_valid, actual_players) tuple.
    """
    try:
        # Use Python on remote host to extract player count
        # Try safe loading first, fall back to unsafe if needed
        python_cmd = f"""
import torch
import sys
try:
    try:
        cp = torch.load('{remote_path}', map_location='cpu', weights_only=True)
    except Exception:
        cp = torch.load('{remote_path}', map_location='cpu', weights_only=False)
    np = cp.get('num_players')
    if np is None:
        sd = cp.get('model_state_dict', cp.get('state_dict', cp))
        if isinstance(sd, dict):
            for k in ['value_fc2.weight', 'value_head.fc2.weight']:
                if k in sd:
                    np = sd[k].shape[0]
                    break
    print(np if np else 'unknown')
except Exception as e:
    print(f'error: {{e}}')
"""
        result = subprocess.run(
            ["ssh", "-o", "ConnectTimeout=10", "-o", "StrictHostKeyChecking=no",
             f"{user}@{host}", f"python3 -c \"{python_cmd}\""],
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode == 0:
            output = result.stdout.strip()
            if output.isdigit():
                actual = int(output)
                return actual == expected_players, actual
            elif output == "unknown":
                return True, None

        return True, None  # Assume valid on error

    except (subprocess.TimeoutExpired, Exception) as e:
        logger.debug(f"Remote player count validation failed: {e}")
        return True, None


def get_phantom_entries(
    db_path: Path,
    config_filter: str | None = None,
    cluster_check: bool = False,
    owc_check: bool = False,
    validate_players: bool = False,
) -> dict[str, list[dict]]:
    """Find all phantom Elo entries (in DB but file doesn't exist or has wrong player count).

    Checks:
    1. Participants with model_path set but file doesn't exist
    2. Elo ratings for participants that don't exist in participants table
       AND don't correspond to any actual model file
    3. (Optional) Models on OWC backup drive
    4. (Optional) Player count mismatches in model files
    """
    clause = ""
    params: tuple = ()
    if config_filter is not None:
        config = parse_config_key_tuple("_".join(config_filter.split()))
        if config is None:
            raise ValueError(f"Invalid config {config_filter!r}, expected board_Np (for example square8_2p)")
        clause = " AND r.board_type = ? AND r.num_players = ?"
        params = config

    # Query 1: Participants with model_path but file doesn't exist
    query1 = """
        SELECT DISTINCT p.participant_id, p.model_path, p.ai_type,
               r.board_type, r.num_players, r.rating, r.games_played
        FROM participants p
        LEFT JOIN elo_ratings r ON p.participant_id = r.participant_id
        WHERE p.model_path IS NOT NULL AND p.model_path != ''
    """
    # Query 2: Elo ratings for non-existent participants (orphaned ratings)
    query2 = """
        SELECT DISTINCT r.participant_id, r.board_type, r.num_players,
               r.rating, r.games_played
        FROM elo_ratings r
        LEFT JOIN participants p ON r.participant_id = p.participant_id
        WHERE p.participant_id IS NULL
    """
    with closing(open_readonly_sqlite(db_path, recover_hot_journal=True)) as conn:
        conn.row_factory = sqlite3.Row
        query1_rows = conn.execute(query1 + clause, params).fetchall()
        query2_rows = conn.execute(query2 + clause, params).fetchall()

    phantoms = []
    recovered = []  # Models found on OWC that could be recovered
    mismatches = []  # Player count mismatches
    cluster_nodes = []

    if cluster_check:
        try:
            cluster_nodes = list(get_cluster_nodes().values())
            logger.info(f"Will check {len(cluster_nodes)} cluster nodes")
        except Exception as e:
            logger.warning(f"Could not load cluster nodes: {e}")

    if owc_check:
        logger.info(f"Will check OWC backup at {OWC_CONFIG['host']}:{OWC_CONFIG['base_path']}")

    for row in query1_rows:
        participant_id = row["participant_id"]
        if is_baseline(participant_id):
            continue

        model_path = row["model_path"]
        num_players = row["num_players"]
        found_locally = find_model_locally(model_path, participant_id)

        # Check player count if found locally and validation requested
        if found_locally and validate_players and num_players:
            is_valid, actual_players = validate_model_player_count(model_path, num_players)
            if not is_valid:
                mismatches.append({
                    "participant_id": participant_id,
                    "model_path": model_path,
                    "board_type": row["board_type"],
                    "num_players": num_players,
                    "actual_players": actual_players,
                    "rating": row["rating"],
                    "games_played": row["games_played"],
                    "ai_type": row["ai_type"],
                    "source": "player_count_mismatch",
                    "reason": f"Expected {num_players} players, model has {actual_players}",
                })
                continue

        if found_locally:
            continue

        if cluster_check and cluster_nodes:
            if check_model_on_cluster(model_path, cluster_nodes):
                continue

        # Check OWC backup
        if owc_check:
            found_on_owc, owc_path = check_model_on_owc(model_path, participant_id)
            if found_on_owc:
                # Validate player count on OWC
                if validate_players and num_players:
                    is_valid, actual = validate_remote_model_player_count(
                        owc_path, num_players, OWC_CONFIG["host"], OWC_CONFIG["user"]
                    )
                    if not is_valid:
                        mismatches.append({
                            "participant_id": participant_id,
                            "model_path": model_path,
                            "owc_path": owc_path,
                            "board_type": row["board_type"],
                            "num_players": num_players,
                            "actual_players": actual,
                            "rating": row["rating"],
                            "games_played": row["games_played"],
                            "ai_type": row["ai_type"],
                            "source": "owc_player_mismatch",
                            "reason": f"OWC model has {actual} players, registered as {num_players}",
                        })
                        continue

                recovered.append({
                    "participant_id": participant_id,
                    "model_path": model_path,
                    "owc_path": owc_path,
                    "board_type": row["board_type"],
                    "num_players": num_players,
                    "rating": row["rating"],
                    "games_played": row["games_played"],
                    "ai_type": row["ai_type"],
                })
                continue

        phantoms.append({
            "participant_id": participant_id,
            "model_path": model_path,
            "board_type": row["board_type"],
            "num_players": row["num_players"],
            "rating": row["rating"],
            "games_played": row["games_played"],
            "ai_type": row["ai_type"],
            "source": "participants_table",
        })

    # Query 2: Elo ratings for non-existent participants (orphaned ratings)
    # These are entries in elo_ratings that either:
    # - Have no corresponding participants entry, OR
    # - Don't correspond to any actual model file
    for row in query2_rows:
        participant_id = row["participant_id"]
        if is_baseline(participant_id):
            continue

        # Check if model might exist as a file
        if find_model_by_participant_id(participant_id):
            continue

        if cluster_check and cluster_nodes:
            if check_model_on_cluster(f"{participant_id}.pth", cluster_nodes):
                continue

        # Check OWC backup for orphaned entries
        if owc_check:
            found_on_owc, owc_path = check_model_on_owc(None, participant_id)
            if found_on_owc:
                num_players = row["num_players"]
                if validate_players and num_players:
                    is_valid, actual = validate_remote_model_player_count(
                        owc_path, num_players, OWC_CONFIG["host"], OWC_CONFIG["user"]
                    )
                    if not is_valid:
                        mismatches.append({
                            "participant_id": participant_id,
                            "model_path": None,
                            "owc_path": owc_path,
                            "board_type": row["board_type"],
                            "num_players": num_players,
                            "actual_players": actual,
                            "rating": row["rating"],
                            "games_played": row["games_played"],
                            "ai_type": None,
                            "source": "owc_orphan_player_mismatch",
                            "reason": f"OWC model has {actual} players, registered as {num_players}",
                        })
                        continue

                recovered.append({
                    "participant_id": participant_id,
                    "model_path": None,
                    "owc_path": owc_path,
                    "board_type": row["board_type"],
                    "num_players": num_players,
                    "rating": row["rating"],
                    "games_played": row["games_played"],
                    "ai_type": None,
                })
                continue

        phantoms.append({
            "participant_id": participant_id,
            "model_path": None,
            "board_type": row["board_type"],
            "num_players": row["num_players"],
            "rating": row["rating"],
            "games_played": row["games_played"],
            "ai_type": None,
            "source": "orphaned_elo_rating",
        })

    # Log summary
    if recovered:
        logger.info(f"Found {len(recovered)} models recoverable from OWC backup")
    if mismatches:
        logger.warning(f"Found {len(mismatches)} player count mismatches")

    return {
        "phantoms": phantoms,
        "recovered": recovered,
        "mismatches": mismatches,
    }


def _delete_phantom_matches(
    conn: sqlite3.Connection, whole: set[str], scoped: set[tuple[str, str, int]]
) -> int:
    """Match decoded participant IDs exactly, scanning the history only once."""
    columns = match_columns(conn, needs_match_id=False)
    fields = ["participant_ids"] if "participant_ids" in columns else []
    for left, right in PLAYER_COLUMNS:
        if left in columns and right in columns:
            fields.extend((left, right))
    if not fields:
        raise ValueError("match_history has no complete participant list or seat pair")

    if scoped:
        if not {"board_type", "num_players"}.issubset(columns):
            raise ValueError("match_history cannot distinguish the selected config")
        fields.extend(("board_type", "num_players"))

    def has_phantom(*values: object) -> bool:
        row = dict(zip(fields, values, strict=True))
        board, count = row.get("board_type"), row.get("num_players")
        # Only older rows lack a list. Never fall back to potentially stale
        # seat columns when a present list is damaged or disagrees with them.
        if row.get("participant_ids") is not None:
            row = {"participant_ids": row["participant_ids"]}
        try:
            players = get_participants(row)
        except (ValueError, RecursionError):
            return False
        return all(isinstance(p, str) for p in players) and any(
            p in whole or (p, board, count) in scoped for p in players
        )

    conn.create_function("has_phantom", len(fields), has_phantom)
    return conn.execute(
        f"DELETE FROM match_history WHERE has_phantom({', '.join(fields)})"
    ).rowcount


def delete_phantom_entries(db_path: Path, phantoms: list[dict]) -> dict:
    """Apply the preview's exact rating keys, preserving other configurations of a model."""
    whole: set[str] = set()
    scoped: set[tuple[str, str, int]] = set()
    for entry in phantoms:
        name = entry["participant_id"]
        board, count = entry.get("board_type"), entry.get("num_players")
        if board is None and count is None:
            # ID-only callers and participants without any rating.
            whole.add(name)
        elif not board or not count:
            raise ValueError("Incomplete rating config")
        else:
            scoped.add((name, board, count))

    if not whole and not scoped:
        return {"participants": 0, "elo_ratings": 0, "match_history": 0}

    with closing(sqlite3.connect(db_path)) as conn, conn:
        ratings = conn.executemany(
            "DELETE FROM elo_ratings WHERE participant_id = ?", [(name,) for name in whole]
        ).rowcount
        if scoped:
            ratings += conn.executemany(
                "DELETE FROM elo_ratings WHERE participant_id = ? AND board_type = ? AND num_players = ?",
                scoped,
            ).rowcount
        matches = _delete_phantom_matches(conn, whole, scoped)
        selected = whole | {name for name, _, _ in scoped}
        players = conn.executemany(
            """DELETE FROM participants WHERE participant_id = ?
               AND NOT EXISTS (SELECT 1 FROM elo_ratings WHERE participant_id = participants.participant_id)""",
            [(name,) for name in selected],
        ).rowcount
    return {"participants": players, "elo_ratings": ratings, "match_history": matches}


def backup_database(db_path: Path) -> Path:
    """Create a backup of the database before modifications."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_sqlite(db_path, db_path.with_name(f"{db_path.stem}_backup_{timestamp}{db_path.suffix}"))
    logger.info(f"Created backup: {backup_path}")
    return backup_path


def main():
    parser = argparse.ArgumentParser(
        description="Clean up phantom Elo entries (models in DB but files don't exist or have wrong player count)"
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=Path("data/unified_elo.db"),
        help="Path to Elo database"
    )
    parser.add_argument(
        "--config",
        type=str,
        help="Limit ratings and matches to one config (for example square8_2p or hex8_4p)"
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually delete phantom entries (default: dry run)"
    )
    parser.add_argument(
        "--cluster-check",
        action="store_true",
        help="Also check cluster nodes for model files (slower)"
    )
    parser.add_argument(
        "--owc-check",
        action="store_true",
        help="Check OWC backup drive on mac-studio for model files"
    )
    parser.add_argument(
        "--validate-players",
        action="store_true",
        help="Validate player count in model files matches registration"
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Output phantom entries to JSON file"
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose output"
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not args.db.exists():
        logger.error(f"Database not found: {args.db}")
        sys.exit(1)

    logger.info(f"Scanning database: {args.db}")
    if args.config:
        logger.info(f"Filtering by config: {args.config}")

    try:
        results = get_phantom_entries(
            args.db,
            config_filter=args.config,
            cluster_check=args.cluster_check,
            owc_check=args.owc_check,
            validate_players=args.validate_players,
        )
    except ValueError as exc:
        parser.error(str(exc))

    phantoms = results["phantoms"]
    recovered = results["recovered"]
    mismatches = results["mismatches"]

    # Report player count mismatches first (critical)
    if mismatches:
        print("\n" + "=" * 80)
        print("PLAYER COUNT MISMATCHES (model player count != registered config)")
        print("=" * 80)
        for m in sorted(mismatches, key=lambda x: -(x["rating"] or 0)):
            rating = m["rating"] or 0
            print(f"  {m['participant_id']:<45} Elo:{rating:>7.1f}  {m['reason']}")
        print(f"\nTotal mismatches: {len(mismatches)} (these have INVALID Elo ratings)")

    # Report recoverable models from OWC
    if recovered:
        print("\n" + "=" * 80)
        print("RECOVERABLE FROM OWC BACKUP")
        print("=" * 80)
        for r in sorted(recovered, key=lambda x: -(x["rating"] or 0))[:20]:
            rating = r["rating"] or 0
            config = f"{r['board_type']}_{r['num_players']}p"
            print(f"  {r['participant_id']:<45} Elo:{rating:>7.1f}  [{config}]")
            print(f"    OWC: {r['owc_path']}")
        if len(recovered) > 20:
            print(f"  ... and {len(recovered) - 20} more")
        print(f"\nTotal recoverable: {len(recovered)}")
        print("Run 'scp armand@100.107.168.125:<owc_path> models/' to recover")

    if not phantoms and not mismatches:
        logger.info("No phantom entries found!")
        return

    # Report phantom entries
    if phantoms:
        print("\n" + "=" * 80)
        print("PHANTOM ENTRIES (no model file found anywhere)")
        print(f"{'Participant ID':<50} {'Rating':>8} {'Games':>8}")
        print("=" * 80)

        by_config = {}
        for p in phantoms:
            config_key = f"{p['board_type']}_{p['num_players']}p"
            if config_key not in by_config:
                by_config[config_key] = []
            by_config[config_key].append(p)

        for config_key in sorted(by_config.keys()):
            print(f"\n[{config_key}]")
            entries = sorted(by_config[config_key], key=lambda x: -(x["rating"] or 0))
            for p in entries[:20]:  # Show top 20 per config
                rating = p["rating"] or 0
                games = p["games_played"] or 0
                print(f"  {p['participant_id']:<48} {rating:>8.1f} {games:>8}")
            if len(entries) > 20:
                print(f"  ... and {len(entries) - 20} more")

        print("\n" + "=" * 80)
        print(f"Total phantom entries: {len(phantoms)}")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"  Phantom entries (no file):        {len(phantoms)}")
    print(f"  Player count mismatches:          {len(mismatches)}")
    print(f"  Recoverable from OWC:             {len(recovered)}")

    # Entries to potentially delete (phantoms + mismatches)
    deletable = phantoms + mismatches

    # Output to JSON if requested
    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({
                "phantoms": phantoms,
                "mismatches": mismatches,
                "recovered": recovered,
            }, f, indent=2)
        logger.info(f"Wrote results to: {args.output_json}")

    # Delete if --execute flag is set
    if args.execute and deletable:
        print("\n")
        confirm = input(f"Delete {len(deletable)} entries (phantoms + mismatches)? (yes/no): ")
        if confirm.lower() != "yes":
            logger.info("Aborted")
            return

        # Create backup first
        backup_path = backup_database(args.db)

        # Delete entries
        deleted = delete_phantom_entries(args.db, deletable)

        logger.info("Deletion complete:")
        logger.info(f"  - Participants deleted: {deleted['participants']}")
        logger.info(f"  - Elo ratings deleted: {deleted['elo_ratings']}")
        logger.info(f"  - Match history deleted: {deleted['match_history']}")
        logger.info(f"Backup saved to: {backup_path}")
    elif deletable:
        print("\nThis was a DRY RUN. Use --execute to actually delete entries.")


if __name__ == "__main__":
    main()
