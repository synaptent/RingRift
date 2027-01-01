"""Content and game-level exclusions for the March 2026 multiplayer exports.

A negative lookup is not source approval. Canonical registry, replay, split and
label checks still apply. See TRAINING_DATA_REGISTRY.md for the incident scope.
"""

from __future__ import annotations

import hashlib
import pickletools
import zipfile
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from app.ai.feature_versions import refuse_mixed_files
from app.training.evaluation_ids import EVALUATION_IDS, UNVERIFIED_IDS

# Size is only a fast negative filter. The SHA-256 identifies the archived bytes.
HELD_EXPORTS = {
    686192: "3f1256cb4a470c0c5d35d367802eecaa52eba8d7dbfa72369d2eab778d84cfc8",  # square19_3p
    34811601: "d8510eec031fc05a6bc4b88e42d3bcf6c39d12d6e22175cb9b93204cfbad7285",  # square19_4p
    1408939: "7af5b0e64f3db6545daa7cc5d0fa6e6fa7d3ac77f6c3eaadb51a88d302d5d49d",  # square8_3p
    18539661: "1ec9f98b89a41eeee01b03b001267bb5f143c02e676d904daef0a73fc658a456",  # square8_4p
}


class TrainingExclusion(ValueError):
    """A blocked input cannot be skipped or downgraded to a quality warning."""


@lru_cache(maxsize=2048)
def is_reserved_id(identifier: str) -> bool:
    clean = identifier.strip()
    for normalized in {clean, clean.lower()}:
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        if digest in EVALUATION_IDS or digest in UNVERIFIED_IDS:
            return True
    return False


ID_FIELDS = ("game_id", "gameId", "db_game_id", "dbGameId", "id")


def has_reserved_id(row: dict) -> bool:
    return any(is_reserved_id(str(row[key])) for key in ID_FIELDS if row.get(key) is not None)


def source_is_reserved(raw: object) -> bool:
    tokens = (
        "gauntlet",
        "tournament",
        "eval",
        "baseline_calibration",
        "soak_test",
        "self_play_soak",
        "selfplay_soak",
        "quarantine",
        "human",
    )
    return any(token in str(raw or "").lower() for token in tokens)


def is_sqlite(path: str | Path) -> bool:
    source = Path(path)
    if not source.is_file():
        return False
    with source.open("rb") as stream:
        return stream.read(16) == b"SQLite format 3\x00"


def reserved_in_sources(paths) -> set[str]:
    """Inspect source memberships before filtering, deduplication or capping."""
    from app.training.export_source_policy import _is_truthy_db_value, _metadata_dict_from_game_meta, has_human_player
    from app.utils.sqlite_utils import open_readonly_sqlite

    reserved = set()
    for path in paths:
        source = Path(path)
        if not is_sqlite(source):
            continue  # The reader decides how missing inputs are handled. Other formats use per-record checks.
        with closing(open_readonly_sqlite(source, recover_hot_journal=True)) as db:
            fields = {row[1] for row in db.execute("PRAGMA table_info(games)")}
            optional = ("source", "metadata_json", "excluded_from_training")
            if not fields.intersection(optional):
                continue
            fields_sql = ", ".join(f if f in fields else "NULL" for f in optional)
            for identifier, label, raw, excluded in db.execute(f"SELECT game_id, {fields_sql} FROM games"):
                meta = _metadata_dict_from_game_meta({"metadata_json": raw})
                if (
                    source_is_reserved(label)
                    or source_is_reserved(meta.get("source"))
                    or _is_truthy_db_value(excluded)
                    or _is_truthy_db_value(meta.get("excluded_from_training"))
                    or has_human_player(meta)
                    or has_reserved_id(meta)
                    or is_reserved_id(str(identifier))
                ):
                    reserved.add(str(identifier))
    return reserved


def analysis_output(path: str | Path) -> bool:
    target = Path(path)
    return all(p.name.startswith(("experimental_", "legacy_")) for p in (target, target.resolve()))


def screen_existing(path: str | Path) -> None:
    if analysis_output(path):
        check_original(path)
    else:
        check_training_input(path)


def check_original(path: str | Path) -> None:
    """Refuse reads for training and replacement of a preserved original, including aliases."""
    target = Path(path)
    try:
        size = target.stat().st_size
    except FileNotFoundError:
        return
    expected = HELD_EXPORTS.get(size)
    if expected is not None and target.is_file():
        digest = hashlib.sha256()
        with target.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() == expected:
            raise TrainingExclusion(f"Excluded March export {expected}: {target}")


def check_export_path(path: str | Path, *, noncanonical: bool) -> None:
    """Check the effective NumPy suffix and a parallel writer's resolved target."""
    requested = Path(path)
    targets = [requested]
    if not str(requested).endswith(".npz"):
        targets.append(Path(str(requested) + ".npz"))
    for target in targets:
        if noncanonical and not analysis_output(target):
            raise SystemExit("Ungated data requires an experimental_ or legacy_ analysis output")
        check_original(target)


def _reject_id(value: str | bytes) -> None:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if is_reserved_id(value):
        raise TrainingExclusion("Reserved evaluation or unverified game in training input")


def _check_column(stream) -> None:
    """Scan only the ID column. Never unpickle historical object arrays."""
    import numpy as np

    fmt = np.lib.format
    version = fmt.read_magic(stream)
    if version not in ((1, 0), (2, 0)):
        raise ValueError("Unsupported game_ids format")
    header = fmt.read_array_header_1_0 if version == (1, 0) else fmt.read_array_header_2_0
    shape, _, dtype = header(stream)
    if len(shape) != 1 or shape[0] < 0:
        raise ValueError("Expected a game_ids vector")
    if dtype.kind == "O":
        # NumPy object vectors encode IDs as string literals, then reuse memo
        # references. Every reused literal is checked at its first occurrence.
        # Inspect opcodes only. Do not execute reducers or import pickle globals.
        in_data = False
        for op, arg, _ in pickletools.genops(stream):
            if op.name == "EMPTY_LIST":
                in_data = True
            if in_data and op.name in {
                "SHORT_BINUNICODE",
                "BINUNICODE",
                "BINUNICODE8",
                "UNICODE",
                "SHORT_BINBYTES",
                "BINBYTES",
                "BINBYTES8",
            }:
                _reject_id(arg)
            elif in_data and op.name not in {
                "EMPTY_LIST",
                "MEMOIZE",
                "BINPUT",
                "LONG_BINPUT",
                "BINGET",
                "LONG_BINGET",
                "APPEND",
                "APPENDS",
                "MARK",
                "FRAME",
                "TUPLE",
                "BUILD",
                "STOP",
            }:
                raise ValueError("Unexpected game ID representation")
        if not in_data:
            raise ValueError("Unsupported object ID encoding")
        return
    if dtype.kind in "iu":
        return  # The reserved identifiers are UUID strings.
    if dtype.kind not in "SU" or dtype.itemsize <= 0 or dtype.itemsize > 16384:
        raise ValueError("Unsupported game_ids type")
    block = max(1, 1048576 // dtype.itemsize)
    for start in range(0, shape[0], block):
        count = min(shape[0] - start, block)
        raw = stream.read(count * dtype.itemsize)
        for value in set(np.frombuffer(raw, dtype=dtype, count=count).tolist()):
            _reject_id(value)


def _check_hdf5(path: Path) -> None:
    import h5py

    with h5py.File(path, "r") as archive:
        if "game_ids" not in archive:
            return
        column = archive["game_ids"]
        if column.ndim != 1 or len(archive["features"]) != len(column):
            raise ValueError("Invalid HDF5 game_ids column")
        if column.dtype.kind in "iu":
            return
        for start in range(0, len(column), 4096):
            for value in set(column[start : start + 4096].tolist()):
                if not isinstance(value, (str, bytes)):
                    raise ValueError("Unsupported HDF5 game ID")
                _reject_id(value)


def check_trainer_inputs(data_path: str | list[str], feature_version: int = 1) -> None:
    """Screen each input before any optional freshness and quality checks."""
    paths = data_path if isinstance(data_path, list) else [data_path]
    for path in paths:
        if path:
            check_training_input(path)
    refuse_mixed_files(paths, feature_version)


def check_training_input(path: str | Path, *, analysis_read: bool = False, hdf5: bool = False) -> None:
    """Apply exclusions before validation overrides, combination or loading."""
    target = Path(path)
    check_original(target)
    if not target.is_file():
        return  # The caller handles missing inputs and other storage formats.
    if not analysis_read and any(p.name.startswith(("experimental_", "legacy_")) for p in (target, target.resolve())):
        raise TrainingExclusion(f"Analysis-only input: {target}")
    try:
        if hdf5 or target.suffix.lower() in {".h5", ".hdf5"}:
            _check_hdf5(target)
            return
        if not zipfile.is_zipfile(target):
            return
        with zipfile.ZipFile(target) as archive:
            if not analysis_read and "analysis_only.npy" in archive.namelist():
                raise TrainingExclusion("Analysis-only export")
            fields = [item for item in archive.infolist() if item.filename in ("game_ids.npy", "game_ids")]
            if not fields:
                return  # Older formats have no row IDs. This cannot qualify their origins.
            if len(fields) != 1:
                raise ValueError("Ambiguous game_ids")
            with archive.open(fields[0]) as stream:
                _check_column(stream)
    except TrainingExclusion:
        raise
    except (ValueError, EOFError, OSError, zipfile.BadZipFile, OverflowError, IndexError, KeyError, TypeError) as exc:
        raise TrainingExclusion(f"Cannot verify game IDs in {target}") from exc
