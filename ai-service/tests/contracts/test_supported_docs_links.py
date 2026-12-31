"""Contract checks for the supported documentation path.

The repository still keeps historical docs, archived plans, and diagnostic
notes. This test intentionally covers only the public/supported docs a fresh
reader is expected to follow first, so archival churn does not block unrelated
work while credibility-critical links remain ratcheted.
"""

from __future__ import annotations

import re
import urllib.parse
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[3]

ENTRY_PAGES = ("README.md", "DOCUMENTATION_INDEX.md", "docs/INDEX.md")
AUDIENCE_GUIDES = {
    "docs/start-here/PLAYER.md": {
        "https://ringrift.ai/sandbox",
        "docs/getting-started/LEARN_IN_2_MINUTES.md",
        "docs/getting-started/GUIDED_FIRST_GAME_TUTORIAL.md",
        "docs/rules/HUMAN_RULES.md",
        "https://ringrift.ai/puzzles",
    },
    "docs/start-here/RESEARCHER.md": {
        "docs/RESULTS.md",
        "docs/REPRODUCIBILITY.md",
        "packages/ringrift-env/README.md",
        "https://github.com/synaptent/RingRift/releases/tag/public-model-artifacts-2026-04-28",
        "docs/research/SILENT_ALPHAZERO_FAILURES_ARTICLE.md",
        "docs/research/MULTIPLAYER_EVALUATION.md",
    },
    "docs/start-here/CONTRIBUTOR.md": {
        "QUICKSTART.md",
        "docs/ARCHITECTURE_OVERVIEW.md",
        "RULES_CANONICAL_SPEC.md",
        "docs/PARITY_RUNBOOK.md",
        "tests/README.md",
        "CONTRIBUTING.md",
    },
}

SUPPORTED_DOCS = (
    *ENTRY_PAGES,
    *AUDIENCE_GUIDES,
    "QUICKSTART.md",
    "docs/PROJECT_BRIEF.md",
    "docs/RESEARCH_SNAPSHOT.md",
    "docs/RESULTS.md",
    "docs/REPRODUCIBILITY.md",
    "docs/research/MULTIPLAYER_EVALUATION.md",
    "docs/ARCHITECTURE_OVERVIEW.md",
    "docs/CODEBASE_QUALITY_PROGRAM.md",
    "docs/security/SECURITY_THREAT_MODEL.md",
    "docs/security/SUPPLY_CHAIN_AND_CI_SECURITY.md",
    "ai-service/app/README.md",
    "ai-service/models/README.md",
    "ai-service/scripts/README.md",
)

MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _links(doc_path: Path, *, navigation_only: bool = False) -> list[tuple[str, Path | None]]:
    text = doc_path.read_text(encoding="utf-8")
    if navigation_only:
        # Examples, comments and images are not clickable navigation.
        text = re.sub(r"<!--.*?-->|^```.*?^```\s*$|^~~~.*?^~~~\s*$", "", text, flags=re.M | re.S)
        text = re.sub(r"`[^`\n]*`", "", text)

    targets: list[tuple[str, Path | None]] = []
    for match in MARKDOWN_LINK_RE.finditer(text):
        if navigation_only and match.group().startswith("!"):
            continue
        raw_target = match.group(1).strip()
        if not raw_target:
            continue

        if raw_target.startswith("<") and raw_target.endswith(">"):
            raw_target = raw_target[1:-1]
        elif " " in raw_target:
            raw_target = raw_target.split()[0]

        parsed = urllib.parse.urlparse(raw_target)
        if parsed.scheme or parsed.netloc or not parsed.path:
            targets.append((raw_target, None))
            continue

        link_path = urllib.parse.unquote(parsed.path)
        if link_path.startswith("/"):
            resolved = REPO_ROOT / link_path.lstrip("/")
        else:
            resolved = doc_path.parent / link_path
        targets.append((raw_target, resolved))

    return targets


def _navigation(doc: str) -> list[str]:
    return [
        resolved.resolve().relative_to(REPO_ROOT).as_posix() if resolved else raw
        for raw, resolved in _links(REPO_ROOT / doc, navigation_only=True)
    ]


def test_audience_destinations_are_within_two_clicks() -> None:
    for entry in ENTRY_PAGES:
        links = set(_navigation(entry))
        missing = AUDIENCE_GUIDES.keys() - links
        assert not missing, f"{entry} must link directly to {sorted(missing)}"
        if entry == "README.md":
            assert "https://ringrift.ai/puzzles" in links

    for guide, destinations in AUDIENCE_GUIDES.items():
        links = _navigation(guide)
        assert 5 <= len(links) <= 10, f"{guide}: expected 5–10 links, got {len(links)}"
        missing = destinations - set(links)
        assert not missing, f"{guide} must link directly to {sorted(missing)}"


def test_navigation_ignores_examples_and_images(tmp_path: Path) -> None:
    page = tmp_path / "guide.md"
    page.write_text(
        "![image](image.png) `[example](inline.md)` <!-- [hidden](draft.md) -->\n"
        "```md\n[example](sample.md)\n```\n"
        "[Rules](rules.md) [Play](https://ringrift.ai/sandbox)\n",
        encoding="utf-8",
    )
    assert _links(page, navigation_only=True) == [
        ("rules.md", tmp_path / "rules.md"),
        ("https://ringrift.ai/sandbox", None),
    ]
    assert ("image.png", tmp_path / "image.png") in _links(page)


def test_supported_docs_exist() -> None:
    missing_docs = [doc for doc in SUPPORTED_DOCS if not (REPO_ROOT / doc).exists()]
    assert not missing_docs, "Supported docs are missing:\n" + "\n".join(missing_docs)


def test_supported_docs_have_no_local_absolute_paths() -> None:
    offenders: list[str] = []
    for doc in SUPPORTED_DOCS:
        doc_path = REPO_ROOT / doc
        text = doc_path.read_text(encoding="utf-8")
        if str(REPO_ROOT) in text:
            offenders.append(doc)

    assert not offenders, "Supported docs contain local machine paths:\n" + "\n".join(offenders)


def test_supported_docs_local_links_resolve() -> None:
    missing_links: list[str] = []
    for doc in SUPPORTED_DOCS:
        doc_path = REPO_ROOT / doc
        for raw_target, resolved in _links(doc_path):
            if resolved is not None and not resolved.exists():
                try:
                    display = resolved.relative_to(REPO_ROOT)
                except ValueError:
                    display = resolved
                missing_links.append(f"{doc}: {raw_target} -> {display}")

    assert not missing_links, "Supported docs contain broken local links:\n" + "\n".join(missing_links)
