"""Every attempt at a training has a file name of its own, and all readers understand it."""

import pytest

from app.utils.candidate_names import (
    candidate_config,
    has_default_version,
    is_candidate_path,
    new_candidate_name,
    newest_candidates,
)


@pytest.mark.parametrize("config_key", ["hex8_2p", "square8_4p", "square19_3p", "hexagonal_2p"])
@pytest.mark.parametrize("version, default", [("", True), ("v2", True), ("v5-heavy", False), ("v4", False)])
@pytest.mark.parametrize("work_id", ["", "1a2b3c4d", "training_square8_2p_v3_17", "../../x y", "v5"])
def test_a_new_name_says_what_the_model_is_for(config_key, version, default, work_id):
    name = new_candidate_name(config_key, version, work_id)

    assert name.startswith(f"candidate_{config_key}_") and name.endswith(".pth")
    assert "/" not in name and " " not in name and name.count(".") == 1
    assert candidate_config(name) == candidate_config(f"models/{name}") == config_key
    assert has_default_version(name) is default
    assert is_candidate_path(f"models/{name}", config_key)


def test_two_attempts_at_a_job_never_share_a_name():
    assert len({new_candidate_name("hex8_2p", "v2", "job") for _ in range(100)}) == 100


@pytest.mark.parametrize("name, config_key", [
    ("candidate_hex8_2p.pth", "hex8_2p"),
    ("candidate_square19_3p_v5-heavy.pth", "square19_3p"),
    ("candidate_hex8_2p", "hex8_2p"),
    ("candidate_033.pth", None),
    ("candidate_hex8_20p.pth", None),
    ("canonical_hex8_2p.pth", None),
])
def test_older_names_are_understood_too(name, config_key):
    assert candidate_config(name) == config_key


@pytest.mark.parametrize("path", [
    None, "", 7, ["models/candidate_hex8_2p.pth"],
    "candidate_hex8_2p.pth",
    "/models/candidate_hex8_2p.pth",
    "models/old/candidate_hex8_2p.pth",
    "models/../models/candidate_hex8_2p.pth",
    "models/candidate_hex8_2p.pth\n",
    "models/candidate_hex8_2p a.pth",
    "models/candidate_hex8_2p.sh",
    "models/candidate_hex8_3p.pth",
    "models/canonical_hex8_2p.pth",
])
def test_other_paths_are_no_candidate_of_the_board(path):
    assert is_candidate_path("models/candidate_hex8_2p.pth", "hex8_2p")
    assert not is_candidate_path(path, "hex8_2p")


def test_the_newest_candidates_of_a_listing():
    listing = """
                           PRE old/
2026-12-25 10:00:00        100 candidate_hex8_2p.pth
2026-12-25 12:00:00        300 candidate_hex8_2p_job-b.pth
2026-12-25 11:00:00        200 candidate_hex8_2p_v4_job-a.pth
2026-12-25 12:00:01         64 candidate_hex8_2p_job-b.pth.sha256
2026-12-24 12:00:00        400 candidate_square8_4p_job-c.pth
2026-12-25 13:00:00        500 canonical_hex8_2p.pth
2026-12-25 13:00:00        500 candidate_../../hex8_2p.pth
"""
    assert newest_candidates(listing, per_config=2) == [
        ("candidate_hex8_2p_job-b.pth", 300),
        ("candidate_hex8_2p_v4_job-a.pth", 200),
        ("candidate_square8_4p_job-c.pth", 400),
    ]
    assert newest_candidates("", per_config=2) == []
