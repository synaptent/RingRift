"""Keep parity reports separate from their inputs, including SQLite sidecars."""

import sys
from argparse import ArgumentParser
from collections.abc import Iterable
from pathlib import Path


def check_summary_path(
    parser: ArgumentParser,
    summary: str | None,
    databases: Iterable[Path],
    other_inputs: Iterable[Path] = (),
    *,
    option: str = "--summary-json",
) -> None:
    if not summary:
        return

    def protected_paths() -> Iterable[Path]:
        yield from other_inputs
        for db in databases:
            bases = [db.resolve()]
            if db.is_symlink():
                bases.append(db)
            for path in bases:
                yield path
                # SQLite can create these after the initial check.
                for suffix in ("-wal", "-shm", "-journal"):
                    yield path.with_name(path.name + suffix)

    try:
        output = Path(summary).resolve()
        if output.is_dir():
            parser.error(f"{option} must be a file path, not a directory: {summary}")
        for source in protected_paths():
            resolved = source.resolve()
            # samefile cannot check future SQLite files. Reserve their spelling
            # across case variants on macOS, where volumes normally fold case.
            future_alias = (
                sys.platform == "darwin"
                and str(output).casefold() == str(resolved).casefold()
                and not resolved.exists()
            )
            if output == resolved or future_alias or (output.exists() and source.exists() and output.samefile(source)):
                parser.error(f"{option} must be separate from replay input {source}")
    except (OSError, RuntimeError) as exc:
        parser.error(f"cannot check {option} path: {exc}")
