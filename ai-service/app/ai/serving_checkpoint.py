"""Shared artifact identity checks for readiness and live play."""

import hashlib
from functools import lru_cache
from pathlib import Path

# April hex8 2p value head saturated even on positions won by player one.
# Key on bytes so a replacement under the same alias can be evaluated.
QUARANTINED = frozenset({
    "f03972ef444f40a241657907bd8955240768825e0ac96d029cf4b15cf4e7ca06",
})


@lru_cache(maxsize=64)
def _digest(path: Path, inode: int, size: int, modified: int, changed: int) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def checkpoint_digest(path: Path) -> str | None:
    try:
        stat = path.stat()
        if stat.st_size > 0 and path.is_file():
            return _digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    except OSError:
        pass
    return None


def serving_path(models: Path, tier) -> Path | None:
    """Prefer exact aliases. Never report a different board or player count."""
    if not tier.use_neural_net:
        return None
    if tier.ai_type.value == "minimax":
        from .nnue import get_nnue_model_path
        return get_nnue_model_path(tier.board_type, tier.num_players, tier.model_id, models_root=models)
    aliases = [tier.model_id]
    if not tier.model_id or tier.model_id.startswith("ringrift_best_"):
        key = f"{tier.board_type.value}_{tier.num_players}p"
        aliases.extend([f"ringrift_best_{key}", f"canonical_{key}"])
    for alias in aliases:
        if not alias:
            continue
        path = models / (alias if alias.endswith(".pth") else f"{alias}.pth")
        if path.is_file():
            return path
    return None


def checksum_matches(path: Path, digest: str) -> bool:
    """Honor every adjacent SHA-256 declaration, including a symlink's target.

    A private checkpoint may have no sidecar. Its actual digest still identifies
    the bytes. Never cache this decision with a successful opening probe, since
    an operator can correct or withdraw a declaration without changing weights.
    """
    try:
        for candidate in {path, path.resolve(strict=True)}:
            sidecar = candidate.with_suffix(candidate.suffix + ".sha256")
            try:
                sidecar.lstat()
            except FileNotFoundError:
                continue
            if not sidecar.is_file() or sidecar.stat().st_size > 4096:
                return False
            lines = sidecar.read_text(encoding="utf-8").splitlines()
            if len(lines) != 1 or lines[0].lower().split(maxsplit=1)[:1] != [digest]:
                return False
    except (OSError, RuntimeError, UnicodeError):
        return False
    return True


def checkpoint_permitted(path: Path, digest: str) -> bool:
    """Recheck declarations on every use, even when the weight bytes are cached."""
    return digest not in QUARANTINED and checksum_matches(path, digest)
