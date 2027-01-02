# Model Artifacts

Large neural-network checkpoints are intentionally not tracked in git. A fresh
clone contains this manifest only. The former S3 archive is unavailable. The
public April release has only the two-player Hex8 and Square8 models, and its
Hex8 file is for archive verification only, see `docs/REPRODUCIBILITY.md`.

Production inference, model-integrity checks, and training jobs that require a
seed checkpoint expect these files in this directory:

- `canonical_hex8_2p.pth`
- `canonical_hex8_3p.pth`
- `canonical_hex8_4p.pth`
- `canonical_hexagonal_2p.pth`
- `canonical_hexagonal_3p.pth`
- `canonical_hexagonal_4p.pth`
- `canonical_square8_2p.pth`
- `canonical_square8_3p.pth`
- `canonical_square8_4p.pth`
- `canonical_square19_2p.pth`
- `canonical_square19_3p.pth`
- `canonical_square19_4p.pth`

The Python contract suite treats this manifest as the source of truth in clean
clones where the checkpoint files are absent. On machines with synced models,
the same contract asserts that local checkpoint files are non-empty.

## Checking ordinary games

The service image reads models from a read-only volume at `/app/models`.
The default, staging and production Compose files mount this directory.
Container health establishes liveness or inventory only. To check a built
image and a prepared local model directory without starting a match, run
the following at the repository root.

```sh
docker compose run --rm --no-deps ai-service python -m scripts.check_playable_ladder --all-selections --require-full
```

This resolves all 120 board, player and level selections and requires legal,
undegraded moves across both two-player small boards. A clean checkout is
expected to fail this release check. A successful opening does not establish
playing strength. Keep the quarantined two-player hex8 digest out of play.

Each adjacent `.pth.sha256` file must contain one SHA-256 digest, optionally
followed by the filename. A malformed or mismatching declaration on the model
alias or its target blocks readiness and play. Verify the source and version
before replacing a model. Rewriting a hash to match unexplained bytes discards
the evidence. A private file without a sidecar can still be evaluated by
digest. Its provenance must be established independently before release.
