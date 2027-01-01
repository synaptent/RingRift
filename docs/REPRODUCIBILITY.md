# Reproducing RingRift Training Results

This document records the exact commands, hyperparameters, and hardware used to produce the reported results.

The checked-in claim map is
[`docs/data/results_evidence_manifest.json`](/docs/data/results_evidence_manifest.json).
Use it to distinguish result numbers that are verifiable from repository files
from claims that require retained operator logs or checkpoints.

## Headline Result

**hex8_2p**: 1500 → 2583.9 estimated promotion-ladder Elo in 47 iterations on the v5-heavy + fv3 reference lane using fixed learning rate self-play. The previous v3-family line reached 1979.8 Elo in 33 iterations and remains documented below as historical context.

## Hardware

- **Training GPU**: NVIDIA GH200 96GB (Lambda Cloud, `gpu_1x_gh200`)
- **CPU**: 64 vCPUs, 432 GB RAM per node
- **Training time**: ~6 hours per iteration (4h selfplay + 1h training + 1h evaluation)
- **Total wall time for the historical v3-family hex8_2p line**: ~200 hours (33 iterations)

## Software

- Python 3.10 (Lambda Ubuntu 22.04)
- PyTorch 2.x with CUDA
- All other dependencies: `pip install -r requirements-dev.txt`

## Verify the public quick-eval models

The [April release](https://github.com/synaptent/RingRift/releases/tag/public-model-artifacts-2026-04-28)
contains two-player Hex8 and Square8 models for quick evaluation. Neither file
establishes the headline Elo, and the Hex8 model is not the fv3 checkpoint.

From the repository root, choose a **new** directory outside the checkout:

```bash
python3 ai-service/scripts/download_public_models.py ../ringrift-april
```

This downloads about 53 MiB from GitHub, joins the numbered parts and checks
both files against the release sidecars and the repository manifest. It uses
only the Python standard library and does not load the models. The April Hex8
file is quarantined; keep it for archive verification only.

If you already have the parts, use the release's `README_RECONSTRUCT_MODEL_PARTS.md`
to join them in a separate `models/` folder. Leave the two `.pth` files and
their `.pth.sha256` sidecars there, not in the checkout.

To check model metadata with the AI service dependencies installed, point
`--root` at the parent of that folder. For the example above:

```bash
cd ai-service
PYTHONPATH=. python scripts/audit_public_model_artifacts.py --published --root ../../ringrift-april
```

For each model the audit compares the file with its sidecar and the
[checked-in release manifest](data/public_model_artifacts.json) before loading
it on CPU to check its board and player count. Omit `--published` to audit local
models without claiming release identity.

`OK` means the file passed these checks, not that it is suitable for play.
Expect `OK (quarantined)` for the April Hex8 file: its value head saturated
even in won positions. The [quarantine list](../ai-service/app/ai/serving_checkpoint.py)
identifies the file by its contents, not its name. The service, game review and
[anchor gauntlet](../ai-service/scripts/run_anchor_gauntlet.py) exclude it.
With `--json`, read `quarantined` separately from `ok`; a missing file has no
known quarantine status (`null`).

## Exact Training Command

### hex8_2p fv3 reference (current frontier: 1500 → 2583.9 estimated promotion-ladder Elo, 19 promotions)

The network named in `--model` no longer exists, so this exact command cannot be
run again. It is kept as a record of the settings.

```bash
cd ai-service
export PYTHONPATH=.

python scripts/minimal_alphazero_loop.py \
  --model models/canonical_hex8_2p_v5_heavy_fv3.pth \
  --board-type hex8 \
  --num-players 2 \
  --iterations 50 \
  --games-per-iter 100 \
  --selfplay-budget 128 \
  --eval-budget 128 \
  --lr 5e-5 \
  --lr-schedule fixed \
  --train-lr-scheduler none \
  --train-window 3 \
  --supplemental-data-dir data/minimal_loop_hex8_2p_v5_heavy_fv3/supplemental \
  --model-version v5-heavy \
  --feature-version 3 \
  --work-dir data/minimal_loop_hex8_2p_v5_heavy_fv3
```

The checked-in evidence for the current frontier is under
[`docs/data/training_runs/2026-05-12/gh200-14_fv3_iter47_frontier`](/docs/data/training_runs/2026-05-12/gh200-14_fv3_iter47_frontier).
The promoted binary checkpoint remains gitignored; its SHA256 is recorded in
[`ai-service/models/canonical_hex8_2p_v5_heavy_fv3.pth.sha256`](/ai-service/models/canonical_hex8_2p_v5_heavy_fv3.pth.sha256).
The Elo scale is audited in
[`docs/research/ELO_RATING_DRIFT_AUDIT_2026-05-12.md`](/docs/research/ELO_RATING_DRIFT_AUDIT_2026-05-12.md);
the short version is that the promotion proof is durable, while the absolute
rating should be treated as a ladder estimate until an anchor gauntlet is run.

### hex8_2p v3-family historical line (previous flagship: 1500 → 1979.8 Elo, 7 promotions)

```bash
cd ai-service
export PYTHONPATH=.

python scripts/minimal_alphazero_loop.py \
  --model models/canonical_hex8_2p.pth \
  --board-type hex8 \
  --num-players 2 \
  --iterations 50 \
  --games-per-iter 100 \
  --selfplay-budget 200 \
  --eval-budget 128 \
  --lr 5e-5 \
  --lr-schedule fixed \
  --train-lr-scheduler none \
  --train-window 5 \
  --work-dir data/minimal_loop_hex8_2p
```

### square8_2p (second result: 1500 → 1782.0 Elo, 5 promotions)

```bash
python scripts/minimal_alphazero_loop.py \
  --model models/canonical_square8_2p.pth \
  --board-type square8 \
  --num-players 2 \
  --iterations 50 \
  --games-per-iter 100 \
  --selfplay-budget 128 \
  --eval-budget 128 \
  --lr 5e-5 \
  --lr-schedule fixed \
  --train-lr-scheduler none \
  --train-window 3 \
  --work-dir data/minimal_loop_square8_2p
```

### Experimental Square8 preset for one GPU

From the repository root, preview the smaller run without loading weights,
creating files or starting training:

```bash
./scripts/run_proven_experiment.sh square8_2p --small --release-root ../ringrift-april --print-only
```

For a real run, use the separate April release directory described above
(`--release-root` is relative to the caller). The wrapper checks the Square8
file against the repository manifest, its sidecar and the quarantine list.
Use an environment without `aws` on PATH: the historical loop attempts fleet
heartbeats through that CLI. Remove `--print-only` **on the wrapper** to run
with these checks. The default output is a new directory at
`ai-service/data/proven_experiments/small/square8_2p`. For another run, pass
a new `--work-dir` (absolute or relative to `ai-service/`) to avoid resuming
an earlier model.

This uses the Square8 v2 network, 32 self-play games per iteration, 64
simulations for both self-play and evaluation, and a starting batch of 64.
The fixed learning rate, three-iteration training window and promotion gates
are unchanged. Evaluation can still take up to 400 games per iteration.
Inspect `estimated_elo` and `total_promotions` in `metrics.jsonl` across the
default ten iterations. These are ladder estimates, not independent ratings.
No consumer-GPU runtime or rising curve has been established for this preset.

## Critical Hyperparameters

| Parameter                   | Value                     | Why                                                             |
| --------------------------- | ------------------------- | --------------------------------------------------------------- |
| `--lr 5e-5`                 | Fixed at 5e-5             | sqrt_decay + cosine caused double LR decay that killed learning |
| `--lr-schedule fixed`       | No iteration-level decay  | Stable learning across all iterations                           |
| `--train-lr-scheduler none` | No epoch-level decay      | Prevents triple-decay (loop × epoch × optimizer)                |
| `--train-window 5`          | Last 5 iterations of data | Balances freshness vs volume                                    |
| `--selfplay-budget 200`     | 200 MCTS simulations      | Higher budget = better data quality                             |
| `--eval-budget 128`         | 128 MCTS simulations      | Sufficient for reliable evaluation                              |

## Evaluation Protocol

Staged evaluation with early exit:

| Stage | Games | Promote If | Reject If |
| ----- | ----- | ---------- | --------- |
| 1     | 50    | > 60%      | < 42%     |
| 2     | 100   | > 56%      | < 46%     |
| 3     | 200   | > 53%      | < 48%     |
| 4     | 400   | > 50.1%    | reject    |

For multiplayer (3p/4p), thresholds are lowered because evaluation pits 1 candidate vs (N-1) copies of the best model.

## Starting Model

The training starts from a randomly initialized model (`canonical_hex8_2p.pth`). The model architecture is:

- **HexNeuralNet_v2**: 12 SE residual blocks, 192 filters
- **Input**: 40 channels (10 base features × 4 history frames)
- **Policy head**: position-aware encoding for hex8 board (61 cells)
- **Value head**: 2-output softmax (player 1 win prob, player 2 win prob)
- **Parameters**: ~10M

## Local evidence

The former S3 archive is unavailable. The repository contains selected
[training records](data/training_runs/) and [paired replay fixtures](../tests/fixtures/search-qualification/pairs/).
From the repository root, run `npm run results:check` and
`node_modules/.bin/jest tests/unit/verifySearchPair.test.ts --runInBand`.
Exact training resumption requires a retained copy of the original checkpoint
and training data. See [Results](RESULTS.md) for validating local histories.

## What Was Learned

1. **Fixed LR is critical**: sqrt_decay + cosine scheduler caused the hex8_2p plateau at 1967.6 for 8 iterations. Switching to fixed 5e-5 immediately produced a promotion.
2. **Multiplayer evaluation is unfair by design**: 1 candidate vs (N-1) best copies means the promotion threshold must be lowered for 3p/4p games.
3. **Data volume matters**: square8_3p with 50 games/iter (2,500 samples) couldn't learn. Increasing to 200 games/iter fixed the data starvation.
4. **GPU process contention is silent**: Two AI instances on one GPU can cause 10x slowdown without any error messages.
