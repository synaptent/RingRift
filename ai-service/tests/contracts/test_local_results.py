"""Exercise the public CLI without private training data or network access."""

import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SCRIPT = ROOT / "scripts/refresh_results_artifacts.py"
CONFIGS = ("hex8_2p", "square8_2p", "square8_3p")


def run(root, *args):
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--snapshot",
            str(root / "snapshot.json"),
            "--out-dir",
            str(root / "charts"),
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def bundle(root, change=None):
    sources = {}
    today = datetime.now(UTC)
    for config in CONFIGS:
        folder = root / "proven_experiments" / config
        folder.mkdir(parents=True)
        rows = [
            {
                "config": config,
                "iteration": i,
                "timestamp": (today - timedelta(days=4 - i)).isoformat(),
                "promoted": True,
                "total_promotions": i,
                "estimated_elo": 1500 + i,
            }
            for i in (1, 2)
        ]
        if config == "square8_3p" and change:
            change(rows)
        data = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (folder / "metrics.jsonl").write_bytes(data)
        sources[config] = {"origin": f"local-run/{config}", "sha256": hashlib.sha256(data).hexdigest()}
    (root / "sources.json").write_text(json.dumps(sources))
    (root / "snapshot.json").write_text(
        json.dumps(
            {
                "as_of": "2026-05-12",
                "replay_check": {"date": "2026-05-12"},
                "training_as_of": "2026-05-01",
                "headline": [{"config": c, "start_elo": 1500} for c in CONFIGS],
            }
        )
    )
    return (today - timedelta(days=2)).date().isoformat()


def test_import_is_read_only_and_refresh_preserves_replay_date(tmp_path):
    expected = bundle(tmp_path)
    before = (tmp_path / "snapshot.json").read_bytes()
    result = run(tmp_path, "--source", str(tmp_path), "--json")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["snapshot"]["training_as_of"] == expected
    assert report["snapshot"]["as_of"] == "2026-05-12"
    assert report["sources"]["hex8_2p"]["records"] == 2
    assert (tmp_path / "snapshot.json").read_bytes() == before
    result = run(tmp_path, "--metrics-root", str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert json.loads((tmp_path / "snapshot.json").read_text()) == report["snapshot"]
    assert len(list((tmp_path / "charts").glob("*.svg"))) == 2


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows.clear(),
        lambda rows: rows.reverse(),
        lambda rows: rows[0].update(iteration=0),
        lambda rows: rows[0].update(iteration=-1),
        lambda rows: rows[0].update(iteration=True),
        lambda rows: rows[0].update(iteration=3),
        lambda rows: rows[1].update(iteration=1),
        lambda rows: rows[1].update(timestamp="bad"),
        lambda rows: rows[1].update(timestamp="2099-01-01T00:00:00Z"),
        lambda rows: rows[1].update(total_promotions=0),
        lambda rows: rows[1].update(estimated_elo=float("nan")),
        lambda rows: rows[1].update(config="hex8_2p"),
    ],
)
def test_invalid_histories_cannot_write(tmp_path, change):
    bundle(tmp_path, change)
    before = (tmp_path / "snapshot.json").read_bytes()
    assert run(tmp_path, "--metrics-root", str(tmp_path)).returncode != 0
    assert (tmp_path / "snapshot.json").read_bytes() == before
    assert not (tmp_path / "charts").exists()


def test_square8_3p_reports_gaps_without_inventing_records(tmp_path):
    def resumed_history(rows):
        # Match the iteration pattern of the archived square8_3p run.
        iterations = [i for i in range(5, 22) if i not in (15, 18)]
        start = datetime.fromisoformat(rows[0]["timestamp"])
        rows[:] = [
            {
                "config": "square8_3p",
                "iteration": iteration,
                "timestamp": (start + timedelta(minutes=index)).isoformat(),
                "promoted": index < 6,
                "total_promotions": min(index + 1, 6),
                "estimated_elo": 1500 + min(index + 1, 6),
            }
            for index, iteration in enumerate(iterations)
        ]

    bundle(tmp_path, resumed_history)
    result = run(tmp_path, "--source", str(tmp_path))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    source = report["sources"]["square8_3p"]
    assert source["records"] == 15
    assert source["missing_iteration_ranges"] == [[1, 4], [15, 15], [18, 18]]
    assert report["sources"]["hex8_2p"]["missing_iteration_ranges"] == []
    assert report["snapshot"]["headline"][2]["promotions"] == 6


def test_all_figures_use_the_common_cutoff(tmp_path):
    bundle(tmp_path, lambda rows: rows.pop())
    result = run(tmp_path, "--source", str(tmp_path))
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["sources"]["square8_2p"]["records"] == 2
    snapshot = report["snapshot"]
    assert [item["promotions"] for item in snapshot["headline"]] == [1, 1, 1]
    assert snapshot["square8_2p_progression"]["points"][-1]["iteration"] == 1


def test_missing_or_tampered_sources_and_redating_fail(tmp_path):
    bundle(tmp_path)
    args = ("--metrics-root", str(tmp_path), "--dry-run")
    assert run(tmp_path, *args, "--as-of", "2099-01-01").returncode != 0
    path = tmp_path / "proven_experiments/hex8_2p/metrics.jsonl"
    path.write_bytes(path.read_bytes() + b"\n")
    assert run(tmp_path, *args).returncode != 0
    path.unlink()
    assert run(tmp_path, *args).returncode != 0


@pytest.mark.parametrize(
    ("age", "warn", "too_old"),
    [
        (20, False, False),
        (21, True, False),
        (30, True, False),
        (31, False, True),
    ],
)
def test_replay_freshness_boundaries(age, warn, too_old, capsys, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from check_results_evidence import _check_snapshot_age

    evidence = {"as_of": (datetime.today().date() - timedelta(days=age)).isoformat()}
    errors, stale = [], []
    _check_snapshot_age(evidence, evidence, errors, stale)
    assert not errors
    assert bool(stale) == too_old
    assert ("::warning::" in capsys.readouterr().out) == warn
