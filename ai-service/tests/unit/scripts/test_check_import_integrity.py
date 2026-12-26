from __future__ import annotations

from pathlib import Path

import pytest

from scripts import check_import_integrity as check


@pytest.fixture
def broken(tmp_path: Path):
    """Write files, return the keys of the broken imports in them."""

    def run(files: dict[str, str]) -> set[str]:
        for name, text in files.items():
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        found = check.ImportChecker(tmp_path, ("shop",)).find_broken()
        return {item.key for item in found}

    return run


def test_finds_a_wrong_name_hidden_in_a_function(broken) -> None:
    """The case CI used to call "All imports OK"."""
    assert broken(
        {
            "shop/till.py": "def count(): ...\n",
            "shop/day.py": (
                "def close():\n"
                "    try:\n"
                "        from shop.till import count, empty\n"
                "        from shop.safe import lock\n"
                "    except ImportError:\n"
                "        pass\n"
            ),
        }
    ) == {"shop/day.py shop.till:empty", "shop/day.py shop.safe"}


def test_resolves_relative_imports_and_submodules(broken) -> None:
    assert broken(
        {
            "shop/__init__.py": "",
            "shop/back/__init__.py": "from .shelf import Shelf\nfrom . import shelf, attic\n",
            "shop/back/shelf.py": "from ..front import door\nfrom .. import nowhere\nclass Shelf: ...\n",
            "shop/front.py": "door = 1\n",
        }
    ) == {"shop/back/__init__.py shop.back:attic", "shop/back/shelf.py shop:nowhere"}


def test_knows_names_made_in_other_ways(broken) -> None:
    """Names from branches, star imports, ``global`` and ``for`` all count."""
    assert not broken(
        {
            "shop/a.py": (
                "try:\n    import fast as engine\nexcept ImportError:\n    engine = None\n"
                "for size in (1, 2): ...\n"
                "def start():\n    global clerk\n    clerk = 1\n"
            ),
            "shop/b.py": "from shop.a import *\n",
            "shop/c.py": "from shop.b import engine, size, clerk\n",
        }
    )


def test_a_name_only_for_type_checkers_does_not_count(broken) -> None:
    assert broken(
        {
            "shop/a.py": "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    from shop.b import B\n",
            "shop/b.py": "class B: ...\n",
            "shop/c.py": "from shop.a import B\n",
        }
    ) == {"shop/c.py shop.a:B"}


def test_a_module_that_cannot_be_loaded_is_not_called_a_broken_import(monkeypatch, tmp_path, capsys) -> None:
    """It may only lack a package on this machine, but the check must not pass."""
    package = tmp_path / "shop_without_oven"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "bread.py").write_text(
        "import a_package_nobody_has\ndef __getattr__(name):\n    return 1\n", encoding="utf-8"
    )
    (package / "day.py").write_text("from shop_without_oven.bread import roll, bun\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    checker = check.ImportChecker(tmp_path, (package.name,))
    monkeypatch.setattr(check, "ImportChecker", lambda: checker)
    listed = {f"{package.name}/day.py {package.name}.bread:roll"}
    monkeypatch.setattr(check, "read_known", lambda: listed)

    assert check.main(["--names-only"]) == 1
    printed = capsys.readouterr().out
    assert "COULD NOT LOAD shop_without_oven.bread" in printed
    assert "a_package_nobody_has" in printed
    assert "NEW:" not in printed
    assert "NO LONGER BROKEN" not in printed


@pytest.mark.parametrize(
    ("found", "known", "passes"),
    [("one", "one", True), ("one two", "one", False), ("one", "one two", False)],
)
def test_the_list_of_known_faults_can_only_shrink(monkeypatch, tmp_path, found, known, passes) -> None:
    listed = tmp_path / "known.txt"
    listed.write_text("# comment\n" + "".join(f"x.py {name}\n" for name in known.split()), encoding="utf-8")
    items = [check.BrokenImport("x.py", 1, name, None) for name in found.split()]
    monkeypatch.setattr(check, "KNOWN_FILE", listed)
    monkeypatch.setattr(check, "read_known", lambda path=listed: {f"x.py {name}" for name in known.split()})
    monkeypatch.setattr(check.ImportChecker, "find_broken", lambda self: items)
    assert check.main(["--names-only"]) == (0 if passes else 1)
