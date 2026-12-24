#!/usr/bin/env python3
"""List folders that are named like a database, such as games/synced/x.db/.

Older versions of the transfer helpers could leave the database inside such a folder, as
x.db/x.db. New pushes refuse to replace the folder, so look for them before a cluster
start. This only lists them. Nothing runs it automatically, and it changes nothing.

Usage:
    python3 scripts/list_database_folders.py data/games

    # On a node, without installing anything there:
    ssh NODE python3 - '~/ringrift/ai-service/data/games' < scripts/list_database_folders.py

Exit code: 0 if there are none, 1 if there are some, 2 if a folder could not be read.
"""

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="List folders that are named like a database.")
    parser.add_argument("folders", nargs="+", help="where to look, including subfolders")
    args = parser.parse_args()

    errors: list[OSError] = []
    found = 0
    for start in args.folders:
        for folder, _, files in os.walk(os.path.expanduser(start), onerror=errors.append):
            if os.path.basename(folder).endswith(".db"):
                found += 1
                print(f"{folder}/ contains: {', '.join(sorted(files)) or 'no files'}")
    for error in errors:
        print(f"Could not read: {error}", file=sys.stderr)
    print(f"{found} folder(s) named like a database")
    return 2 if errors else int(found > 0)


if __name__ == "__main__":
    sys.exit(main())
