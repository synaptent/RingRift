# RingRift Reviewer Guide

This is the shortest path for a cold outside reviewer to evaluate RingRift
without getting lost in historical training and operations surfaces.

## Review Thesis

RingRift should be judged first on its supported path:

1. A novel deterministic board game that is playable in the browser.
2. A canonical TypeScript rules engine reused by product hosts.
3. A Python AI and replay-parity mirror for training and inference.
4. A narrow minimal-loop training harness that produced the checked-in results.

The most credible current story is not "every experimental lane is strong." It
is that the supported two-player training path can improve small-board models,
and that the project has unusually explicit contract tests and evidence for
silent AlphaZero failure modes.

Everything else is secondary until the supported path is understood.

## Ten-Minute Review Path

If you want to see the product before reading, run:

```bash
npm install
npm run play
```

This opens the no-account Human-vs-AI sandbox at
`http://localhost:5173/sandbox?preset=hex8-1h-1ai`. This preset starts the browser client. Check the named opponent
before play. If remote play is unavailable, a weaker local opponent requires
consent. A browser-local move cannot establish a neural ladder result.

Read these in order:

1. [README.md](/README.md)
2. [QUICKSTART.md](/QUICKSTART.md)
3. [docs/RESULTS.md](/docs/RESULTS.md)
4. [docs/REPRODUCIBILITY.md](/docs/REPRODUCIBILITY.md)
5. [docs/ARCHITECTURE_OVERVIEW.md](/docs/ARCHITECTURE_OVERVIEW.md)
6. [docs/LESSONS_LEARNED.md](/docs/LESSONS_LEARNED.md)
7. [docs/LESSONS_LEARNED_2026-04.md](/docs/LESSONS_LEARNED_2026-04.md) - dated
   training-debugging addendum; useful for process review, not a headline
   results source.
8. [docs/research/SILENT_ALPHAZERO_FAILURES.md](/docs/research/SILENT_ALPHAZERO_FAILURES.md) -
   reusable AlphaZero failure catalog with tests and evidence pointers. For a
   standalone account, read [the article and its detection checklist](/docs/research/SILENT_ALPHAZERO_FAILURES_ARTICLE.md).
9. [docs/research/FV3_QUALITY_GATE_RESUME_NOTE_2026-04-29.md](/docs/research/FV3_QUALITY_GATE_RESUME_NOTE_2026-04-29.md) -
   live-run evidence where staged eval said promote but a resume-limited
   quality-gate sample blocked iter 12 before iter 13 clean-promoted.

Then inspect these code surfaces:

1. [src/shared/engine](/src/shared/engine) - canonical rules engine.
2. [src/client](/src/client) - playable React client.
3. [src/server](/src/server) - backend host and WebSocket surface.
4. [ai-service/app/rules](/ai-service/app/rules) - Python rules contracts.
5. [ai-service/scripts/minimal_alphazero_loop.py](/ai-service/scripts/minimal_alphazero_loop.py) - supported training loop.
6. [ringrift-env](/packages/ringrift-env/README.md) - run a seeded game and inspect
   its legal actions without installing the training stack. The package uses
   the Python rules in this checkout; it does not bundle a second engine.

To check a playable example, start from the [chain puzzle page](/src/client/pages/ChainPuzzlePage.tsx).
The [puzzle miner](/ai-service/scripts/mine_chain_capture_puzzles.py) produces the source
positions. The [public projection](/src/shared/puzzles/compactChainBank.ts) leaves out
source metadata and replay history. The [client](/src/client/utils/chainPuzzle.ts)
checks the solution against legal moves from the shared engine.

For AI and training code, use [docs/data/ai_surface_manifest.json](/docs/data/ai_surface_manifest.json)
as the explicit supported-vs-experimental boundary.

## Evidence Boundary

The public result claims are intentionally narrower than live operator context.

- Checked-in claims live in [docs/data/results_snapshot.json](/docs/data/results_snapshot.json).
- Claim provenance lives in [docs/data/results_evidence_manifest.json](/docs/data/results_evidence_manifest.json).
- Larger artifacts such as checkpoints, full metrics logs, and training NPZ files are not in git. Their former S3 archive is unavailable, see [docs/REPRODUCIBILITY.md](/docs/REPRODUCIBILITY.md).
- Live cluster updates should not be promoted into public claims until their artifacts are mirrored or explicitly recorded in the evidence manifest.
- The 2026-04-29 fv3 quality-gate resume note is not a headline result; it is
  a checked-in failure-analysis artifact with copied metrics.
- The `gh200-8` v4 multiplayer retry of April 2026 was a diagnostic, not a
  multiplayer-strength claim. The 2026-04-30 fixed-seat and padded-target
  fixes prove that the retry can train and evaluate through the intended
  mechanical path, but early post-fix eval was weak. Treat that lane as
  operational evidence until its verdict and seat-balance analysis are
  preserved.
- The `gh200-12` square8_3p recovery similarly proves that max-slot
  multiplayer targets can train against fixed-seat heads after the
  2026-04-30 loss fix. It should not be presented as a strength result unless
  the post-fix eval trajectory supports that claim.

This boundary is deliberate. It is better for RingRift to underclaim than to ask
a reviewer to trust chat logs or oral history.

## Trust Commands

Run these before deeper review:

```bash
python3 scripts/check_github_workflows.py
python3 scripts/check_reviewer_surface.py
python3 scripts/check_ai_surface.py
python3 scripts/check_results_evidence.py
python3 scripts/build_reviewer_packet.py --clean
bash scripts/check_supported_path.sh
npm run test:coverage:rules-critical
npm run test:coverage:training-contracts
npm run build
```

For Python-only training and parity work:

```bash
cd ai-service
PYTHONPATH=. python3 -m pytest tests/unit/ tests/contracts/ -x -q --timeout=120
```

For rules/product work:

```bash
npm run test:p0-robustness
```

## What To Ignore At First

Do not start with the whole repository tree. It contains years of experiments,
cluster automation, diagnostics, and archived plans.

Treat these as secondary until needed:

- `ai-service/archive/`
- `docs/archive/`
- broad cluster orchestration under `ai-service/scripts`
- large compatibility shims under `ai-service/app/ai` and `ai-service/app/game_engine`
- internal planning notes under `docs/planning`

The important distinction is not "delete everything else." It is "do not confuse
support infrastructure with the proof path."

## Local evidence review

Run `npm run results:check` to verify the published claims, charts and replay
date. The 30-day limit applies to the replay check, see
[Renew the published dates](#renew-the-published-dates). The training results cover
the period through 12 May 2026. The reviewer packet includes the checked-in
evidence. See [Results](RESULTS.md) for the local import procedure.

For a local AI readiness check, run from the ai-service directory with the
Python dependencies installed.

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 RINGRIFT_FORCE_CPU=1 RINGRIFT_USE_PARALLEL_EVAL=false \
  python3 scripts/check_playable_ladder.py --all-selections --require-full
```

This queries every selection separately and plays a legal opening for each
available priority tier. It fails if a two-player hex8 or square8 tier is
unavailable. Keep experiments in qualify_search.py separate from ordinary
play. An opening test cannot establish a difficulty ranking.

## Renew the published dates

The results and the two lists below carry the date of their last review. On pull
requests and in the merge queue, a date that is too old gives a warning and
blocks nothing. The daily workflow
[Results freshness](/.github/workflows/results-freshness.yml) then fails until a
maintainer has done the review and merged the new date. A missing, unreadable or
future date fails everywhere.

GitHub notifies only the person who created that workflow or last changed its
schedule. Everyone else sees a failed run on the Actions tab.

No command sets a date for you, because the review comes first. Run the commands
from the repository root after `npm ci`.

**Results, every 30 days**

1. Replay the recorded games:
   `node_modules/.bin/jest tests/unit/verifySearchPair.test.ts --runInBand`.
2. If the test passes, set that day in `as_of` and in `date` under `replay_check`, in both
   [results_snapshot.json](/docs/data/results_snapshot.json) and
   [results_evidence_manifest.json](/docs/data/results_evidence_manifest.json).
   Set it in the "Replay check" heading of [Results](RESULTS.md) too.
3. Run `npm run results:check`.

If the replay fails, leave the date as it is and find the cause first.

**List for reviewers, every 45 days**

1. Read [reviewer_surface_manifest.json](/docs/data/reviewer_surface_manifest.json)
   and correct what is no longer true.
2. Set that day in `as_of`.
3. Run `npm run reviewer:check`.

**List of supported AI code, every 45 days**

1. Read [ai_surface_manifest.json](/docs/data/ai_surface_manifest.json) and
   correct what is no longer true.
2. Set that day in `as_of`.
3. Run `npm run ai:surface:check`.

## Current Reviewer Risks

The project is strongest on rules correctness, parity discipline, and honest
result caveats. It is weakest where a reviewer has to separate supported code
from historical surface area.

Highest-signal improvement areas:

1. Keep the public evidence pack current from machine-readable snapshots.
2. Keep new fv3 and reliability-fix artifacts mirrored into evidence manifests
   before changing public result claims.
3. Continue shrinking or archiving non-supported scripts.
4. Extend non-zero coverage thresholds beyond the current TypeScript rules engine and Python training-contract ratchets.
5. Tighten Python typing for parity and checkpoint-contract modules.
6. Package result artifacts so the headline claims can be audited without private cluster access.

## Reviewer Surface Manifest

The machine-readable map for this guide is
[docs/data/reviewer_surface_manifest.json](/docs/data/reviewer_surface_manifest.json).
It is validated by [scripts/check_reviewer_surface.py](/scripts/check_reviewer_surface.py).
The AI/training support boundary is
[docs/data/ai_surface_manifest.json](/docs/data/ai_surface_manifest.json) and is
validated by [scripts/check_ai_surface.py](/scripts/check_ai_surface.py).
To copy the supported docs, result snapshots, evidence manifest, and result
visuals into a compact local packet, run
[scripts/build_reviewer_packet.py](/scripts/build_reviewer_packet.py).
