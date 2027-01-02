# RingRift Results

This document summarizes the current research evidence from the RingRift self-play training project.

The training table is historical. Its last source update was May 12, 2026
(fv3 reference frontier evidence mirrored after iteration 47). These ratings
cannot establish the strength of a current playable level.
All of them were measured with the [classic rules](rules/STANDARD_RULES.md), not with the points of new games since
December 2026.

## Replay check on January 2, 2027

GitHub's check replayed the games on that day. The
[paired replay test](../tests/unit/verifySearchPair.test.ts) reproduced all 466 recorded
continuation states across four games from an empty board.
Hex8 took 140 and 148 actions and square8 took 90 and 88, with seats reversed
on each board. This checks historical legacy-v1 fingerprints. Those fingerprints
omit ring order, so new evidence also requires ordered state verification.
The snapshot date covers this check. The training date remains separate.

For claim provenance, see
[`docs/data/results_evidence_manifest.json`](/docs/data/results_evidence_manifest.json).
It separates checked-in claims from historical external artifacts.

## What can still be checked

The training computers and their archive are no longer available.

- `hex8_2p`, `2583.9`: the recorded win rates are checked in, and the rating
  recalculated from them matches. The network no longer exists, so its strength
  cannot be tested again.
- `square8_2p`, `1782.0`: source no longer available, not checked again.
- `hex8_3p`, `35%` reject: source no longer available, not checked again.
- `square8_3p`, `1534.9`: the headline keeps the first promotion. The
  [later record](data/training_status.json) ends at `1717.6` with `6` promotions.
  Its ratings up to iteration `25` used the old formula described below.

## Headline Results

| Config       | Start Elo | Best Reported Elo | Promotions | Status                                                                                                  |
| ------------ | --------: | ----------------: | ---------: | ------------------------------------------------------------------------------------------------------- |
| `hex8_2p`    |    `1500` |          `2583.9` |       `19` | May frontier; v5-heavy + fv3 `gh200-14` reference lane promoted at `66.0%` over `50` games in iter `47` |
| `square8_2p` |    `1500` |          `1782.0` |        `5` | Iterations `34` and `35` both promoted at `62%`; source no longer available, not checked again          |
| `square8_3p` |    `1500` |          `1534.9` |        `1` | First promotion; a later record ends at `1717.6` with `6` promotions                                    |
| `hex8_3p`    |    `1500` |          `1500.0` |        `0` | First completed hex multiplayer eval rejected at `35%`; source no longer available, not checked again   |
| `square8_4p` |    `1500` |          `1500.0` |        `0` | No proven improvement above baseline                                                                    |

> Multiplayer Elo caveat: pre-`dfb3d20c1` `3p/4p` `estimated_elo` values were
> logged with a `2p`-only promotion formula. The historical numbers below are
> preserved as written for provenance and should be recomputed before comparing
> old multiplayer runs against new post-fix data. `2p` numbers were always
> correct, and `1500.0` baseline rows remain numerically unchanged because they
> have no promotions yet. See [Issue
> #90](https://github.com/synaptent/RingRift/issues/90).
>
> Elo scale caveat: the `hex8_2p` number is an estimated
> promotion-ladder Elo. The promotion evidence is checked in, but the absolute
> rating can drift until the frontier is periodically anchored against fixed
> checkpoints or a rating pool. See
> [`docs/research/ELO_RATING_DRIFT_AUDIT_2026-05-12.md`](/docs/research/ELO_RATING_DRIFT_AUDIT_2026-05-12.md).

![Headline results snapshot](assets/results/headline_results.svg)

## Why These Results Matter

RingRift was built as a novel deterministic strategy game plus an end-to-end AlphaZero-style training system. The central question was not only whether the system could run, but whether it could produce real iterative neural-network improvement on a nontrivial new game.

The answer is now yes.

The strongest evidence is still `hex8_2p`: the current v5-heavy + fv3 reference lane has now crossed `2500` estimated promotion-ladder Elo, reaching `2583.9` after a stage-1 `66.0%` promotion at iteration `47`. The independent `seed_d` fv3 replica has also reached `2193.4` Elo with `20` promotions, which makes the fv3 result much less likely to be a single-seed accident. `square8_2p` remains the second board proof point, reaching `1782.0` Elo with `5` promotions after two consecutive `62%` promotions at iterations `34` and `35`.

The current state is still not a universal success story, though: only `2` of `12` configs have strong evidence of improvement, multiplayer remains weak, and larger boards remain unproven.

## Concrete Evidence

### `hex8_2p`

- Best reported Elo: `2583.9` estimated promotion-ladder Elo
- Promotions: `19` on the v5-heavy + fv3 `gh200-14` reference lane
- Latest verified fv3 milestone: iteration `47` promoted at `66.0%` over `50` staged eval games
- Historical v3-family milestone: `1979.8` Elo after `7` promotions, followed by an exact `50.0%` stage-4 reject at iteration `36`
- Interpretation: strong iterative improvement from the `1500` baseline, with the newer fv3 feature schema breaking above the earlier v3-family `1979.8` plateau

Current fv3 frontier evidence:

| Iteration | Win Rate |        Eval Games | Result  | Estimated Elo |
| --------- | -------: | ----------------: | ------- | ------------: |
| `47`      |  `66.0%` | `50` staged games | promote |      `2583.9` |

The checked-in evidence for this promotion is
[`docs/data/training_runs/2026-05-12/gh200-14_fv3_iter47_frontier/iter047_final.json`](/docs/data/training_runs/2026-05-12/gh200-14_fv3_iter47_frontier/iter047_final.json).
The network itself no longer exists, so its strength cannot be tested again. Its
hash is recorded in
[`ai-service/models/canonical_hex8_2p_v5_heavy_fv3.pth.sha256`](/ai-service/models/canonical_hex8_2p_v5_heavy_fv3.pth.sha256)
and matched `best.pth` on `gh200-14` when this evidence was copied.

Promotion progression from the archived gh200-8 `metrics.jsonl`:

| Iteration | Win Rate |         Eval Games | Result  | Estimated Elo |
| --------- | -------: | -----------------: | ------- | ------------: |
| `2`       |  `60.0%` |  `30` staged games | promote |      `1570.4` |
| `7`       |  `60.0%` |  `50` staged games | promote |      `1640.8` |
| `9`       |  `62.0%` |  `50` staged games | promote |      `1725.9` |
| `13`      |  `60.0%` |  `50` staged games | promote |      `1796.3` |
| `17`      |  `66.0%` |  `50` staged games | promote |      `1911.6` |
| `21`      |  `58.0%` |  `50` staged games | promote |      `1967.6` |
| `33`      |  `51.8%` | `400` staged games | promote |      `1979.8` |

The April 15 v3-family line remains useful historical context: it proved the original small-board path could climb near `2000`, then flattened. The May 2026 fv3 reference result is now the current `hex8_2p` frontier, and the older `1979.8` checkpoint should be read as the baseline the feature-schema experiment surpassed.

### `hex8_2p` v4 Experiment

This run is no longer active. It was an experiment and did not produce a headline result. How it ended is not recorded here.

| Field            | Value                                                                                     |
| ---------------- | ----------------------------------------------------------------------------------------- |
| Hypothesis       | A v4 attention-style architecture can eventually challenge the current `hex8_2p` frontier |
| Baseline         | `1979.8` Elo from the supported v3/v2-family checkpoint                                   |
| Success criteria | Promote above `1979.8` within the experiment window                                       |
| Hardware         | `gh200-8`                                                                                 |
| Start date       | April 15, 2026                                                                            |

First completed v4 iterations (source: `gh200-8` node `metrics.jsonl`, never checked in):

| Iteration | Win Rate |  Eval Games | Result  | Estimated Elo |
| --------- | -------: | ----------: | ------- | ------------: |
| `7`       |  `55.0%` | `200` games | promote |      `1534.9` |
| `8`       |  `43.0%` | `100` games | reject  |      `1534.9` |

Interpretation: the training-probe fix committed at `beafb4a07` unstuck the v4 pipeline (previously all iterations failed at the architecture-version-mismatch probe). v4 then completed iterations and produced one promotion, but it started from a `1500` baseline and stayed far below the fv3 `2583.9` result.

These numbers are diagnostic, not a headline strength claim.

### `hex8_2p` v5-heavy Experiment

A second architecture experiment was launched April 17 on `gh200-11`.

| Field            | Value                                                                                                                                       |
| ---------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| Hypothesis       | A v5-heavy architecture (FiLM-conditioned heuristic features + optional GNN + spatial policy heads) can succeed where v4 attention does not |
| Baseline         | Same as v4: `1979.8` Elo from supported v3/v2-family checkpoint                                                                             |
| Success criteria | Promote above `1979.8` within the experiment window; the fv3 reference lane has now done this with a `2583.9` frontier                      |
| Hardware         | `gh200-11`                                                                                                                                  |
| Start date       | April 17, 2026                                                                                                                              |
| Status           | No longer active; no usable result, see below                                                                                               |

Prerequisites landed immediately before launch:

- `6aff2c65c feat(training): export v5 heuristic features from selfplay jsonl`
- `1848182b9 fix(training): align v5-heavy bootstrap schema`

Iterations `5` to `7` each won `47.5%` while the evaluation recorded a constant value of `0.0`. According to the [April 20 diagnosis](planning/V5_HEAVY_VALUE_HEAD_PATHOLOGY_2026-04-20.md), the evaluation most likely fed the network the wrong input format, so these iterations do not show how strong the architecture is. The replication study below used other runs, which started on April 24.

### `hex8_2p` v5-heavy + fv3 Replication Study (April 24–May 12)

A 4-seed architectural replication of the v5-heavy line with feature-version 3, plus a `gh200-14` reference seed. The frontier network of the reference seed, `canonical_hex8_2p_v5_heavy_fv3.pth`, no longer exists. Its hash and `canonical_hex8_2p_v5_heavy_fv3.provenance.json` are checked in under `ai-service/models/`.

| Field                     | Value                                                                                                                                                                         |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reference seed            | `gh200-14` (19 promotions, frontier `2583.9` estimated promotion-ladder Elo, iteration 48 selfplay active at the May 12 evidence snapshot)                                    |
| Replicas                  | `gh200-8` (seed_a, retired 0/7), `gh200-11` (seed_b, 2/6), `gh200-13` (seed_c, 0/7), `gh200-10` (seed_d, now 20/36 and `2193.4` Elo)                                          |
| April 30 replica snapshot | 6 promotions in 26 verdicts = `23%` promotion rate before the reference lane continued to `19` promotions and seed_d to `20` promotions by May 12                             |
| Reference target          | `12.5%` per-iter promotion rate (replication strengthens)                                                                                                                     |
| seed_d profile            | Hottest replica: `20/36` promotions, frontier Elo `2193.4`; iter 36 promoted at `53.14%` over `239` games                                                                     |
| Reference jump            | iter 12→13 broke a 4-iter plateau at `1587` Elo. iter 20 jumped to `2028.3`, iter 34 lifted the frontier to `2241.7`, iter 42 reached `2327.8`, and iter 47 reached `2583.9`. |

Reference-lane Elo trajectory: `1500 → 1502 → 1587 → 1787 → 1797 → 1897 → 2028 → 2223 → 2242 → 2244 → 2314 → 2328 → 2398 → 2469 → 2584`.

The reference lane reaching `2583.9` estimated promotion-ladder Elo across 19 promotions, while seed_d independently reached `2193.4` Elo across 20 promotions, validates that the v5-heavy + fv3 architectural hypothesis produces real iterative improvement on a fresh feature schema, not a single-seed accident.

### `square8_2p`

This remains the clearest recent improvement story after `hex8_2p`.

Recent progression:

| Iteration | Win Rate |         Eval Games | Result  | Estimated Elo |
| --------- | -------: | -----------------: | ------- | ------------: |
| `29`      |  `54.5%` | `200` staged games | promote |      `1531.4` |
| `30`      |  `60.0%` |  `50` staged games | promote |      `1601.8` |
| `32`      |  `51.5%` | `400` staged games | promote |      `1612.2` |
| `33`      |  `40.0%` |  `50` staged games | reject  |      `1612.2` |
| `34`      |  `62.0%` |  `50` staged games | promote |      `1697.3` |
| `35`      |  `62.0%` |  `50` staged games | promote |      `1782.0` |

![square8_2p progression](assets/results/square8_2p_progression.svg)

Important context:

- iteration `29` onward came after the minimal loop gained true fixed-LR support end to end
- iterations `34` and `35` are back-to-back `62%` promotions, moving the public square8_2p line from `1601.8` to `1782.0`
- The square8_2p headline came from the gh200-9 `data/minimal_loop_square8_2p/metrics.jsonl` node log and its former archive copy. Neither is available any more, so these numbers were not checked again.
- `square8_2p` is now the clearest proof that the cleaned-up minimal-loop stack works on more than one supported 2-player configuration

### `hex8_3p`

- Best reported Elo: `1500.0`
- Promotions: `0`
- First completed result: iteration `1` rejected at `35%` over `400` staged eval games. Source no longer available, not checked again.

This result matters because it proves the hex multiplayer path can at least complete the full minimal-loop cycle under the current harness. It does not count as evidence of improvement. The correct interpretation is: first clean result achieved, but no strength gain demonstrated yet.

### `square8_3p`

- Published Elo: `1534.9`
- Promotions: `1`
- Best promotion came at iteration `6` with a `55%` win rate

This should be treated cautiously. Multiplayer evaluation was corrected later to rotate one candidate seat per game fairly, but the corrected seat-fair results remain weak: iteration `19` rejected at `20%`, iteration `21` rejected at `30%`, and the later promotions are narrow.

The published `1534.9` Elo figure predates commit `dfb3d20c1` and is preserved
as the contemporaneous trainer estimate, not a retroactively corrected
multiplayer Elo number.

The [checked-in history](data/training_runs/2026-04-28/sq8_3p_gh200-12.metrics.jsonl)
goes on to iteration `42` and ends at `1717.6` with `6` promotions. Its ratings up
to iteration `25` used the old formula. Recalculated with the current formula, the
first promotion counts for about `155` points and the five later ones for about
`62` together. Those five won between `34.25%` and `36%` over `400` games each, where
equal strength gives `33.3%`.

On April 17, 2026, the node was on iteration `26` self-play after a restart that deployed A1 per-seat WR tracking (commit `98736c566`). Evaluations completed after that surface a `seat_wr` map in the quality-gate output and compare per-seat wins against the same iteration's selfplay seat distribution rather than a uniform-seat assumption. Two explanations remained open: (1) the candidate is genuinely weak, or (2) evaluation seat assignment is structurally biased despite the rotation fix.

The result is still not strong enough to claim robust multiplayer progress. What it does show is that the multiplayer path is no longer blocked by the earlier evaluator bug; the later promotions are too narrow to be persuasive evidence.

### `square8_4p`

- Best reported Elo: `1500.0`
- Promotions: `0`
- Latest completed eval in the status snapshot was roughly `46%`

This configuration has not demonstrated improvement above baseline. It remains scientifically unproven and is not part of the current strongest evidence path.

## April 15 Methodology And Operations State

The most important fact about the April 15 state is that the training claim now depends more on preserving uninterrupted runtime than on adding more orchestration. The minimal loop has already demonstrated the core research result. The plan at that time was to:

- keep the `2583.9` fv3 `hex8_2p` frontier as the flagship evidence while retaining the `1979.8` v3-family checkpoint as historical context
- keep pushing `square8_2p`, which had just promoted to `1782.0`
- use fresh architecture work on `hex8_2p` while treating the fv3 reference lane as the current frontier
- keep collecting multiplayer data without overclaiming weak evaluations

The April role-based runtime was organized as a fleet:

- `5` trainers: `gh200-8` (a `hex8_2p` `v4` architecture experiment), `gh200-9` (`square8_2p`), `gh200-10` (`hex8_3p`), `gh200-12` (`square8_3p`), and `gh200-14` (later the `hex8_2p` fv3 reference lane)
- `2` selfplay workers: `gh200-11` feeding `hex8_2p`, and `gh200-13` feeding `square8_2p`
- `1` dedicated evaluator: `vultr-a100-20gb`

The GH200 computers are no longer available, and no other fleet has replaced them.

The reason for this role split was operational, not cosmetic: trainers must spend GPU time on uninterrupted minimal-loop training, while selfplay workers produce supplemental policy data without spawning extra GPU work on trainer nodes.

## What Had To Be Fixed Before These Results Were Trustworthy

The current results only became defensible after several bug families were removed.

### Training-contract and model-selection drift

- square `56`-channel helpers still defaulted to the wrong architecture family in multiple places
- hex heavy channel contracts also drifted across helpers

### Rules and parity issues

- hex territory victory thresholds were wrong in the mutable-state mirror
- structural stalemate resolution was incomplete and biased
- helper-level victory labeling had multiple non-canonical fallbacks

### Experiment-harness issues

- “fixed LR” canaries were not truly fixed end-to-end because the inner training subprocess still hardcoded a scheduler
- multiplayer evaluation incorrectly gave the candidate multiple seats in the same game on some runs
- trainer nodes previously allowed P2P selfplay work to contend for the same GPU, which made loop timing and progress unreliable

The reported April 2026 results should be understood as post-fix results, not as evidence from the earlier buggy harness.

### Hyperparameter and threshold corrections that now matter

- fixed learning rate `5e-5` is now the proven baseline on the supported path
- staged evaluation is the active promotion gate
- multiplayer promotion thresholds were corrected so 3-player and 4-player runs are judged against the right criteria instead of the 2-player defaults

These changes are part of why the `hex8_2p` and `square8_2p` results should be treated as current evidence, while earlier unstable or misconfigured runs should not.

### Silent failures discovered and fixed during the fv3 replication run (April 28–30)

The fv3 replication study surfaced four additional silent-failure modes that did not crash, corrupt artifacts, or produce loss-curve anomalies, but did invalidate the scientific interpretation of individual iterations or whole iterations of compute. Each was reproducer'd, fixed, and tested before the cluster moved on.

- **Quality-gate critical override on partial sample after eval resume.** `staged_evaluate()` checkpointed only per-game outcomes for resume; when an evaluation resumed near the end of a stage, `QualityGateTracker._openings` had move-level data from at most one post-resume game, so its `MODE_COLLAPSE` check fired `(1/1 games)` automatically. The CRITICAL verdict overrode an SPRT promote decision and silently rejected a real `72%` win-rate iteration. Fix `4e1b7e20e fix(coordination): persist quality-gate tracker state across eval resume` adds tracker state to the eval checkpoint and adds a "partial sample" detection so resumed evaluations can no longer trigger CRITICAL overrides on degenerate denominators. The [resume analysis and recorded metrics](research/FV3_QUALITY_GATE_RESUME_NOTE_2026-04-29.md) document the partial sample. The reference lane's iter `13`/`14`/`15` promotions are direct validation that this fix does not regress legitimate promotions.
- **Hex multiplayer fixed-seat metadata mismatch.** v4 hex multi-player heads were widening 3-player heads to 4-player, so a strict-resized 3-player checkpoint reported `model.num_players=4` against `target_values.shape=(B, 3)` and aborted training every iteration. Fix `fe3497e8d fix(training): keep hex multiplayer heads fixed-seat`. Tests cover 3p hex v4 construction, 3p transfer metadata + tensor shapes, and the no-next-selfplay failure guard.
- **Padded multiplayer value targets.** `multi_player_value_loss` expected pred_values and target_values to share the same shape; 3-player fixed-seat models received 4-slot `values_mp` NPZ data and aborted training. Fix `3a482e0bd fix(training): mask padded slots in multiplayer value/rank targets` masks inactive padding so 3-player models can train against 4-slot encoded targets.
- **Master-loop silent advance past failed training.** Pre-fix, `minimal_alphazero_loop.py` would log a training failure but bump the iter counter and start the next selfplay against unchanged `best.pth`, accumulating hours of selfplay against a frozen model with no candidate ever produced. Fix shipped alongside `fe3497e8d`: the loop now halts on training failure before starting the next selfplay iteration.

These four are added to the `docs/research/SILENT_ALPHAZERO_FAILURES.md` catalog (as Failure 6, 7, 7-companion, and 8). The full catalog is intentionally a project deliverable — every entry is a contract-mismatch class that other AlphaZero-style codebases are likely to share, with file:line citations and tests.

### Supplemental policy-data pipeline

The supplemental policy-data path is now proven far enough to matter operationally:

- selfplay workers generate policy-bearing Gumbel JSONL
- ingestion converts those raw files into supplemental NPZ shards
- those shards land in the target trainers' supplemental directories with metadata manifests

That is the key end-to-end evidence needed for the current role-based architecture. It means workers can produce useful policy-bearing data for the trainers without pretending the main training claim depends only on pure trainer-local selfplay.

## Staged Evaluation

The current minimal loop uses staged evaluation with early exit for clear wins and losses.

| Stage | Cumulative Games | Promote If |        Reject If |
| ----- | ---------------: | ---------: | ---------------: |
| 1     |             `50` |    `> 60%` |          `< 42%` |
| 2     |            `100` |    `> 56%` |          `< 46%` |
| 3     |            `200` |    `> 53%` |          `< 48%` |
| 4     |            `400` |  `> 50.1%` | otherwise reject |

This replaced a weaker fixed-size eval regime that made near-threshold runs hard to interpret.

## Strength Context

Approximate calibration context for interpreting the headline Elo numbers:

| Opponent / Baseline | Approximate Elo | Interpretation                                |
| ------------------- | --------------: | --------------------------------------------- |
| Random              |          `~400` | Legal-move baseline; useful only as a floor   |
| Heuristic           |         `~1200` | Hand-built strategic baseline                 |
| MCTS-medium         |         `~1700` | Search-heavy non-training baseline            |
| `square8_2p` NN     |        `1782.0` | Now above the approximate MCTS-medium context |
| `hex8_2p` NN        |        `2583.9` | Current fv3 frontier neural self-play result  |

These baselines are approximate calibration anchors, not new training results.
They are included to make the `1782.0` and `2583.9` claims easier to interpret.

## Limitations

The project is not “finished” in a research sense.

Current limitations:

- `hex8_2p` has a real flagship result, but the proof is still concentrated in one small-board 2-player configuration
- `square8_2p` is much stronger at `1782.0`, but it still needs more promotions before the second-board story feels fully mature
- `square8_3p` is published with one promotion; the later ones are narrow, so it still looks weak under the corrected evaluator
- `hex8_3p` can complete the cycle, but its first result was still a clear reject
- `square8_4p` remains at baseline
- larger boards and other 3-4 player configs remain much slower and less mature
- the strongest results still come from cluster runs, not commodity local hardware

## Reproducing The Supported Path

The supported public entry point is:

```bash
./scripts/run_proven_experiment.sh hex8_2p
./scripts/run_proven_experiment.sh square8_2p
```

That script launches the same minimal-loop configurations used for the reported results and writes:

- `metrics.jsonl`
- `summary.json`
- `models/best.pth`

under `ai-service/data/proven_experiments/<config>/`.

For a local refresh, supply one complete history per configuration under
`proven_experiments/<config>/metrics.jsonl` or `minimal_loop_<config>/metrics.jsonl`.
The bundle root needs a `sources.json` object keyed by `hex8_2p`, `square8_2p`
and `square8_3p`. Each entry needs an `origin` run identifier and a `sha256`
digest from the source. Verify the run identity and multiplayer rating formula
against the original records before publication.

```bash
npm run --silent results:import -- --source /path/to/bundle --json
npm run results:refresh -- --metrics-root /path/to/bundle --dry-run
npm run results:refresh -- --metrics-root /path/to/bundle
```

The import receipt lists missing iterations as inclusive ranges in
`missing_iteration_ranges`, including any gap before the first record.
Only recorded iterations contribute to the results.
Refresh writes the snapshot and charts after
validating every history. Its training date is the earliest of the three
final record dates. All figures use records through that date. The replay date
requires a separate replay check.

When a headline number changes, update
[`docs/data/results_evidence_manifest.json`](/docs/data/results_evidence_manifest.json)
in the same patch so readers can see whether the claim is repo-verifiable,
backed by historical external records, or still operator-reported. Record
the receipt and training date, reconcile the public summaries, then run
`npm run results:check`.

## Bottom Line

RingRift has credible evidence that its neural self-play system can produce stronger models over time on more than one configuration.

That evidence is real, but it is still narrow. The strongest supported claim is:

- `hex8_2p` improved from `1500` to `2583.9` estimated promotion-ladder Elo
- `square8_2p` improved from `1500` to `1782.0`
- the corrected minimal-loop stack, fixed-LR baseline, staged evaluator, and role-based fleet were sufficient to produce that evidence

The next challenge is not proving that the loop can ever improve. It is:

1. keep the supported path reproducible and uninterrupted long enough to finish more iterations
2. see whether `square8_2p` can sustain the two-promotion surge and whether alternate `hex8_2p` architectures can challenge the current fv3 frontier
3. extend the proof to multiplayer and larger-board paths without overstating weak results
