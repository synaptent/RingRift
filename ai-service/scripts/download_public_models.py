"""Reconstruct the two April quick-eval files without loading any weights."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from http.client import HTTPException
from pathlib import Path
from urllib.request import urlopen

MANIFEST = Path(__file__).resolve().parents[2] / "docs/data/public_model_artifacts.json"
RELEASE = "https://github.com/synaptent/RingRift/releases/download/public-model-artifacts-2026-04-28"
PART_SIZE = 1 << 20


def _fetch(name: str, limit: int) -> bytes:
    with urlopen(f"{RELEASE}/{name}", timeout=30) as response:
        data = response.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"Oversized asset: {name}")
    return data


def _reconstruct(folder: Path, config: str, entry: dict) -> None:
    name = f"canonical_{config}.pth"
    size = entry["size_bytes"]
    if entry["path"] != f"ai-service/models/{name}" or type(size) is not int or size <= 0:
        raise ValueError(f"Invalid release manifest for {config}")
    sidecar = _fetch(f"{name}.sha256", 4096)
    if sidecar.decode("ascii").split() != [entry["sha256"], name]:
        raise ValueError(f"Release checksum disagrees with the repository for {name}")

    digest = hashlib.sha256()
    with (folder / name).open("xb") as output:
        for index, offset in enumerate(range(0, size, PART_SIZE)):
            part = f"{name}.part-{index:03d}"
            expected = min(size - offset, PART_SIZE)
            data = _fetch(part, expected)
            if len(data) != expected:
                raise ValueError(f"Truncated asset: {part}")
            digest.update(data)
            output.write(data)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"Reconstructed checksum mismatch for {name}")
    (folder / f"{name}.sha256").write_bytes(sidecar)


def download(destination: Path) -> None:
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Choose a new directory: {destination}")
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))["artifacts"]
    # Stage both on the destination filesystem. Never merge with a models tree.
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        models = Path(staging) / "models"
        models.mkdir()
        for config in ("hex8_2p", "square8_2p"):
            _reconstruct(models, config, entries[config])
        destination.mkdir()
        models.rename(destination / "models")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="new directory under an existing parent")
    args = parser.parse_args()
    try:
        download(args.destination)
    except (OSError, HTTPException, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Verified April release files in {args.destination / 'models'}")
    print("Hex8 is quarantined. Archive integrity is not evidence of playing strength.")


if __name__ == "__main__":
    main()
