#!/usr/bin/env python3
"""Check that Python imports inside this service can succeed.

Two passes:

1. Load every module under ``app/`` the way a program would.
2. Read every ``import`` of our own code in ``app/`` and ``scripts/``, also the
   ones inside functions and behind ``except ImportError``, and check that the
   module and the name exist. A wrong name there does not stop anything: the
   feature behind it silently switches itself off.

Broken imports that are already known are listed in
``config/known_broken_imports.txt``. The list may only get shorter: a new broken
import fails, and so does a listed one that has been repaired or removed. A module
whose names can only be read by loading it, and that does not load, fails too.

Exit code 0 = no new faults, 1 = faults found.

Usage:
    cd ai-service && PYTHONPATH=. python3 scripts/check_import_integrity.py
    python3 scripts/check_import_integrity.py --names-only          # pass 2, loads almost nothing
    python3 scripts/check_import_integrity.py --names-only --list   # all of them, with line numbers
    python3 scripts/check_import_integrity.py --names-only --write-known
"""
from __future__ import annotations

import argparse
import ast
import gc
import importlib
import pkgutil
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

KNOWN_FILE = ROOT / "config" / "known_broken_imports.txt"
PACKAGES = ("app", "scripts")
SKIP_PARTS = {"__pycache__", "archive"}

# Modules that are known to fail on CI (missing native deps, etc.)
SKIP_MODULES = {
    "app.ai.gpu_parallel_games",  # Requires CUDA
    "app.ai.gpu_batch_state",     # Requires CUDA
}


@dataclass(frozen=True)
class BrokenImport:
    """An import of our own code that can never succeed."""

    path: str
    line: int
    module: str
    name: str | None  # None: the module itself does not exist

    @property
    def key(self) -> str:
        """Identity without the line number, so unrelated edits don't matter."""
        return f"{self.path} {self.module}" + (f":{self.name}" if self.name else "")


class _Source:
    """One file, walked once."""

    def __init__(self, tree: ast.Module) -> None:
        self.tree = tree
        self.imports: list[ast.Import | ast.ImportFrom] = []
        self.global_names: set[str] = set()
        self.edits_globals = False
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imports.append(node)
            elif isinstance(node, ast.Global):
                self.global_names.update(node.names)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "globals":
                self.edits_globals = True


class ImportChecker:
    """Resolves names in our own packages by reading the source."""

    def __init__(self, root: Path = ROOT, packages: tuple[str, ...] = PACKAGES) -> None:
        self.root = root
        self.packages = packages
        self._names: dict[str, set[str] | None] = {}
        self._sources: dict[Path, _Source] = {}
        self.not_loaded: dict[str, str] = {}  # module -> why; its names could not be checked

    def _read(self, path: Path) -> _Source:
        if path not in self._sources:
            self._sources[path] = _Source(ast.parse(path.read_text(encoding="utf-8")))
        return self._sources[path]

    def find_broken(self) -> list[BrokenImport]:
        broken: list[BrokenImport] = []
        for package in self.packages:
            for path in sorted((self.root / package).rglob("*.py")):
                rel = path.relative_to(self.root)
                if not SKIP_PARTS.intersection(rel.parts):
                    broken.extend(self._check_file(path, rel.as_posix()))
        return broken

    def _check_file(self, path: Path, rel: str) -> Iterator[BrokenImport]:
        package = rel.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        if path.name != "__init__.py":
            package = package.rpartition(".")[0]
        for node in self._read(path).imports:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if self._is_ours(alias.name) and not self._exists(alias.name):
                        yield BrokenImport(rel, node.lineno, alias.name, None)
            else:
                module = _target(node, package)
                if not self._is_ours(module):
                    continue
                if not self._exists(module):
                    yield BrokenImport(rel, node.lineno, module, None)
                    continue
                for alias in node.names:
                    if alias.name != "*" and not self._has_name(module, alias.name):
                        yield BrokenImport(rel, node.lineno, module, alias.name)

    def _is_ours(self, module: str) -> bool:
        return module.split(".")[0] in self.packages

    def _source(self, module: str) -> Path | None:
        path = self.root.joinpath(*module.split("."))
        for candidate in (path / "__init__.py", path.with_suffix(".py")):
            if candidate.is_file():
                return candidate
        return None

    def _exists(self, module: str) -> bool:
        return self._source(module) is not None or self.root.joinpath(*module.split(".")).is_dir()

    def _has_name(self, module: str, name: str) -> bool:
        if self._exists(f"{module}.{name}"):
            return True
        names = self._module_names(module)
        if names is not None:
            return name in names
        # The module makes up its names while running, so it has to be asked.
        if module in self.not_loaded:
            return True
        try:
            loaded = importlib.import_module(module)
        except Exception as e:
            self.not_loaded[module] = f"{type(e).__name__}: {e}"
            return True
        try:
            return hasattr(loaded, name)
        except Exception:
            return False

    def _module_names(self, module: str) -> set[str] | None:
        """Names a module defines, or None when only running it can tell."""
        if module not in self._names:
            self._names[module] = set()  # a cycle of star imports ends here
            source = self._source(module)
            if source is not None:
                self._names[module] = self._read_names(module, source)
        return self._names[module]

    def _read_names(self, module: str, source: Path) -> set[str] | None:
        read = self._read(source)
        if read.edits_globals:
            return None
        names = {"__name__", "__file__", "__doc__", "__path__"} | read.global_names
        package = module if source.name == "__init__.py" else module.rpartition(".")[0]
        for node in _module_level(read.tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == "__getattr__":
                    return None
                names.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                names.add(node.id)
            elif isinstance(node, ast.Import):
                names.update(a.asname or a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                target = _target(node, package)
                for alias in node.names:
                    if alias.name != "*":
                        # "from . import x" in a package's own file needs a real x.
                        if target != module or self._exists(f"{module}.{alias.name}"):
                            names.add(alias.asname or alias.name)
                        continue
                    starred = self._module_names(target) if self._is_ours(target) else None
                    if starred is None:
                        return None
                    names.update(starred)
        return names


def _target(node: ast.ImportFrom, package: str) -> str:
    """The module a from-import names, with leading dots resolved."""
    if not node.level:
        return node.module or ""
    parts = package.split(".")
    base = parts[: len(parts) - node.level + 1]
    return ".".join(base + ([node.module] if node.module else []))


def _module_level(tree: ast.Module) -> Iterator[ast.AST]:
    """Everything that runs when the module loads, except type-checking blocks."""
    todo: list[ast.AST] = list(tree.body)
    while todo:
        node = todo.pop()
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            todo.extend(node.orelse)
            continue
        todo.extend(ast.iter_child_nodes(node))


def read_known(path: Path = KNOWN_FILE) -> set[str]:
    if not path.exists():
        return set()
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return {line for line in lines if line and not line.startswith("#")}


def check_names(args: argparse.Namespace) -> bool:
    gc.disable()  # hundreds of large syntax trees; collecting them doubles the time
    try:
        checker = ImportChecker()
        broken = checker.find_broken()
    finally:
        gc.enable()
    if args.list:
        for item in broken:
            print(f"{item.path}:{item.line}: {item.module}" + (f" has no {item.name}" if item.name else " does not exist"))
    found = {item.key for item in broken}
    for module, error in checker.not_loaded.items():
        print(f"  COULD NOT LOAD {module}, so its names are not checked: {error}")
    if args.write_known and not checker.not_loaded:
        header = (
            "# Imports of our own code that can never succeed (see scripts/check_import_integrity.py).\n"
            "# Repair or remove them; never add a line. Form: file module[:name]\n"
        )
        KNOWN_FILE.write_text(header + "".join(f"{key}\n" for key in sorted(found)), encoding="utf-8")
    known = read_known()
    new, gone = sorted(found - known), sorted(known - found)
    gone = [key for key in gone if key.split(" ", 1)[1].partition(":")[0] not in checker.not_loaded]
    print(f"Import name check: {len(found)} broken, {len(known)} of them known, {len(new)} new")
    for key in new:
        print(f"  NEW: {key}")
    for key in gone:
        print(f"  NO LONGER BROKEN, delete from {KNOWN_FILE.name}: {key}")
    return not new and not gone and not checker.not_loaded


def check_loading() -> bool:
    t0 = time.time()
    failures = []
    success = 0
    skipped = 0

    for info in pkgutil.walk_packages(
        [str(ROOT / "app")], prefix="app."
    ):
        if info.name in SKIP_MODULES:
            skipped += 1
            continue
        try:
            importlib.import_module(info.name)
            success += 1
        except Exception as e:
            err_type = type(e).__name__
            failures.append((info.name, f"{err_type}: {e}"))

    elapsed = time.time() - t0

    print(f"Import integrity check: {success} passed, {len(failures)} failed, "
          f"{skipped} skipped ({elapsed:.1f}s)")

    if failures:
        print(f"\nFAILED IMPORTS ({len(failures)}):")
        for name, err in sorted(failures):
            print(f"  {name}: {err}")
        return False
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--names-only", action="store_true", help="skip loading every module")
    parser.add_argument("--list", action="store_true", help="print every broken import with its line")
    parser.add_argument("--write-known", action="store_true", help="rewrite the list of known broken imports")
    args = parser.parse_args(argv)

    loaded = args.names_only or check_loading()
    return 0 if check_names(args) and loaded else 1


if __name__ == "__main__":
    sys.exit(main())
