"""Feature versions of the network inputs, and the checks that keep version 4 apart.

Versions 1 to 3 describe the most dangerous opponent with the older choice, see
``select_threat_opponent_half_board_goal``. From version 4 on, the encoders use the
corrected choice. Version 4 also includes everything version 3 changed. The arrays
have the same shape in all versions, so only the version number tells them apart.
Networks and files without a number are older than version 4.

The checks here refuse only mixes that involve version 4 or later. Versions 1 to 3
keep the checks that each program already has. No default uses version 4.
"""

from __future__ import annotations

import zipfile
import zlib
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

CORRECTED_THREAT_VERSION = 4
LATEST_FEATURE_VERSION = 4
VERSION_IN_WEIGHTS = "feature_version_of_inputs"


def uses_corrected_threat(version: Any) -> bool:
    return isinstance(version, (int, np.integer)) and version >= CORRECTED_THREAT_VERSION


def supported_feature_version(version: Any) -> int:
    """The version as a number. A version newer than this code can't be encoded."""
    number = int(version)
    if number > LATEST_FEATURE_VERSION:
        raise ValueError(f"Feature version {number} is not known here. The latest is {LATEST_FEATURE_VERSION}.")
    return number


def refuse_feature_version_mix(first: int | None, second: int | None, what: str) -> None:
    """Raise if the two versions differ and one of them is 4 or later. None: no version is recorded."""
    if first != second and (uses_corrected_threat(first) or uses_corrected_threat(second)):
        raise ValueError(
            f"{what}: feature versions {first or 'not recorded'} and {second or 'not recorded'} can't be mixed. "
            "From version 4 on, the inputs for 3 and 4 players describe another opponent."
        )


def set_network_feature_version(network: Any, version: Any) -> None:
    """Give a network its feature version. From version 4 on it also becomes part of the weights.

    So it stays with every copy of the weights, in files and in memory. A strict load into
    a network of another version fails. Networks before version 4 keep their weights as they are.
    """
    import torch

    network.feature_version = version
    network = getattr(network, "_orig_mod", network)  # torch.compile
    network = getattr(network, "module", network)  # Several graphics cards
    if uses_corrected_threat(version):
        weight = next(network.parameters(), None)
        # Not a whole-number type: averaging networks would cut 3.9999 down to 3
        value = torch.tensor(float(version), device=None if weight is None else weight.device)
        network.register_buffer(VERSION_IN_WEIGHTS, value)
    elif VERSION_IN_WEIGHTS in getattr(network, "_buffers", ()):
        del network._buffers[VERSION_IN_WEIGHTS]


def weights_feature_version(weights: Any) -> int | None:
    """The version inside a network's weights, or None before version 4."""
    if not isinstance(weights, dict):
        return None
    for name, value in weights.items():
        if isinstance(name, str) and name.rpartition(".")[2] == VERSION_IN_WEIGHTS:
            number = round(float(value))
            if not uses_corrected_threat(number) or abs(float(value) - number) > 0.01:
                raise ValueError(f"The feature version in the weights is unusable: {float(value)}")
            return number
    return None


def load_network_weights(network: Any, weights: Any, **options: Any) -> Any:
    """``network.load_state_dict`` for programs that play or rate a network.

    It takes over the version, and sets weights that are too small to matter to zero.
    """
    follow_weights_feature_version(network, weights)
    result = network.load_state_dict(weights, **options)
    zero_subnormal_weights(network)
    return result


def zero_subnormal_weights(network: Any) -> int:
    """Set weights smaller than the smallest normal number (1.2e-38 for float32) to zero. Returns how many.

    Weight decay leaves such numbers behind in channels that a network no longer uses. They
    don't change a move, but many processors compute with them many times slower: with 4 million
    of them, the network for 3 players on the large hex board needed seconds for one position.
    Only the network in memory changes, never the file.
    """
    import torch

    count = 0
    with torch.no_grad():
        for weight in network.state_dict().values():
            if not isinstance(weight, torch.Tensor) or not weight.is_floating_point():
                continue
            tiny = (weight != 0) & (weight.abs() < torch.finfo(weight.dtype).tiny)
            found = int(tiny.sum())
            if found:
                weight.masked_fill_(tiny, 0.0)
                count += found
    return count


def follow_weights_feature_version(network: Any, weights: Any) -> None:
    version = weights_feature_version(weights)
    if version is not None:
        set_network_feature_version(network, version)


def refuse_weights_of_other_version(network: Any, weights: Any) -> None:
    """For programs that load only the matching weights: they would leave the version out."""
    refuse_feature_version_mix(
        weights_feature_version(network.state_dict()), weights_feature_version(weights), "Network and weights")


def refuse_mixed_weights(networks: list[Any]) -> None:
    """For programs that average networks."""
    for weights in networks[1:]:
        refuse_feature_version_mix(
            weights_feature_version(networks[0]), weights_feature_version(weights), "Averaged networks")


def network_feature_version(checkpoint: Any, config: Any) -> int | None:
    """The version in a checkpoint's weights, else the one in its metadata ``config``, else None."""
    if isinstance(checkpoint, dict):
        weights = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint
        version = weights_feature_version(weights)
        if version is not None:
            return version
    return config.get("feature_version") if isinstance(config, dict) else None


class UnusableFeatureVersion(ValueError):
    """A readable training file whose version field isn't one whole number."""


def _is_hdf5(path: Path) -> bool:
    """By content: some programs read a file whatever its name ends with."""
    # User blocks are arbitrary bytes, including valid-looking ZIP or NumPy headers.
    try:
        import h5py
    except ImportError:
        return False  # NumPy-only installations cannot consume HDF5.
    if not h5py.is_hdf5(str(path)):
        return False
    if zipfile.is_zipfile(path):
        raise UnusableFeatureVersion(f"{path}: ambiguous HDF5 and ZIP training file")
    return True


def _whole_number(path: Path, read: Callable[[], Any]) -> int:
    try:
        value = np.asarray(read())
        if value.size == 1 and value.dtype.kind in "iu":
            return int(value.item())
    except (OSError, EOFError, ValueError, TypeError, KeyError, zipfile.BadZipFile, zlib.error) as exc:
        raise UnusableFeatureVersion(f"{path}: the recorded feature version can't be read") from exc
    raise UnusableFeatureVersion(f"{path}: the recorded feature version isn't one whole number")


def file_feature_version(path: str | Path) -> int | None:
    """The version recorded in a training file, or None. Raises if it is recorded but unusable."""
    path = Path(path)
    if _is_hdf5(path):
        import h5py

        with h5py.File(path, "r") as data:
            return _whole_number(path, lambda: data["feature_version"][()]) if "feature_version" in data else None
    data = np.load(path, allow_pickle=False)
    if not isinstance(data, np.lib.npyio.NpzFile):
        return None  # A single array has no room for a version
    with data:
        count = data.files.count("feature_version")
        if count > 1:
            raise UnusableFeatureVersion(f"{path}: records more than one feature version")
        return _whole_number(path, lambda: data["feature_version"]) if count else None


def refuse_mixed_files(paths: Iterable[str | Path], version: int | None = None) -> None:
    """Raise if files of version 4 or later would be mixed with others, or used as another version.

    Without ``version`` the files are only compared with each other.
    """
    known = version is not None
    for path in paths:
        if not path or not Path(path).exists():
            continue
        try:
            found = file_feature_version(path)
        except UnusableFeatureVersion:
            raise
        except (OSError, EOFError, ValueError, zipfile.BadZipFile):
            continue  # Unreadable: the program that reads it decides what to do
        if known:
            refuse_feature_version_mix(version, found, f"Training file {path}")
        else:
            version, known = found, True


def refuse_if_version_gets_lost(path: str | Path) -> None:
    """For programs that don't pass the version on: their result would look like an older one."""
    refuse_feature_version_mix(file_feature_version(path), None, f"{path}, in a program that doesn't record the version")
