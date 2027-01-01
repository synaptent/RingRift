"""Exercise the public download with a tiny in-memory release, never GitHub."""

import hashlib
import io
import json

import pytest

from scripts import download_public_models as downloader


@pytest.fixture
def release(tmp_path, monkeypatch):
    entries = {}
    assets = {}
    for config in ("hex8_2p", "square8_2p"):
        name = f"canonical_{config}.pth"
        data = config.encode()
        digest = hashlib.sha256(data).hexdigest()
        entries[config] = {
            "path": f"ai-service/models/{name}",
            "size_bytes": len(data),
            "sha256": digest,
        }
        assets[f"{name}.sha256"] = f"{digest}  {name}\n".encode()
        for i, offset in enumerate(range(0, len(data), 3)):
            assets[f"{name}.part-{i:03d}"] = data[offset:offset + 3]

    def fetch(url, *, timeout):
        assert url.startswith(downloader.RELEASE + "/") and timeout > 0
        name = url.rsplit("/", 1)[1]
        if name not in assets:
            raise OSError(f"Missing: {name}")
        return io.BytesIO(assets[name])

    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"artifacts": entries}))
    monkeypatch.setattr(downloader, "MANIFEST", manifest)
    monkeypatch.setattr(downloader, "PART_SIZE", 3)
    monkeypatch.setattr(downloader, "urlopen", fetch)
    return assets


def test_verify_both_files_and_never_replace_an_existing_directory(tmp_path, release):
    output = tmp_path / "April release"
    downloader.download(output)
    for config in ("hex8_2p", "square8_2p"):
        model = output / "models" / f"canonical_{config}.pth"
        assert model.read_bytes() == config.encode()
        assert model.with_suffix(".pth.sha256").read_bytes() == release[f"{model.name}.sha256"]
    release.clear()
    with pytest.raises(FileExistsError):
        downloader.download(output)
    assert (output / "models/canonical_square8_2p.pth").read_bytes() == b"square8_2p"


@pytest.mark.parametrize("bad_part", [None, b"xx", b"xxx", b"xxxx"])
def test_bad_second_model_does_not_leave_a_partial_release(tmp_path, release, bad_part):
    name = "canonical_square8_2p.pth.part-001"
    if bad_part is None:
        del release[name]
    else:
        release[name] = bad_part
    output = tmp_path / "release"
    with pytest.raises((ValueError, OSError)):
        downloader.download(output)
    assert not output.exists()


def test_wrong_sidecar_is_not_trusted(tmp_path, release):
    release["canonical_hex8_2p.pth.sha256"] = release["canonical_square8_2p.pth.sha256"]
    with pytest.raises(ValueError, match="disagrees"):
        downloader.download(tmp_path / "release")
