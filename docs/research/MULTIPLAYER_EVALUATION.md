# What does a 36% win rate mean in three-player RingRift?

In one Square8 evaluation a new network won 144 of 400 games and replaced
the previous best network. Why was 36% enough? The candidate controlled
**one seat**, and two copies of its predecessor controlled the others.
The result met a training rule. It did not establish an independent strength
rating.

[RingRift](../GAME_RULES.md) is a deterministic board game in which moving
stacks of rings changes who controls space and which captures remain possible.
In the [AlphaZero training loop](../../ai-service/scripts/minimal_alphazero_loop.py),
a network guides search, self-play generates
training examples, and a new candidate challenges the incumbent. This note
uses [historical classic-rules results](../RESULTS.md), not the strength of
today's playable levels or games under the [new rules](../rules/STANDARD_RULES.md).

## Read the game counts before the rating

The [Square8 three-player log](../data/training_runs/2026-04-28/sq8_3p_gh200-12.metrics.jsonl)
contains these examples. Look up the `iteration` field, not the line number:
the file starts at 5 and has gaps. None of these rows recorded draws.

| Iteration | Candidate wins / games | Recorded result                                    |
| --------: | ---------------------: | -------------------------------------------------- |
|         6 |               55 / 100 | Promoted; no per-seat breakdown in this row        |
|        19 |                10 / 50 | Rejected at the first stage                        |
|        21 |                15 / 50 | Rejected at the first stage                        |
|        42 |              144 / 400 | Promoted at the final stage; quality checks passed |

The [headline snapshot](../data/results_evidence_manifest.json) reports one
promotion and 1534.9 estimated Elo. Iteration 42 in the [April 28 summary](../data/training_runs/2026-04-28/summary.csv)
reports six cumulative promotions. Do not splice these into a single calibrated
curve: the [results caveat](../RESULTS.md#headline-results) identifies an
earlier two-player rating formula, and even the decision thresholds changed.

For example, at iteration 21 the [recorded evaluator revision](https://github.com/synaptent/RingRift/blob/64a3d17f56f9d646f0608a02d27e7e0671170ff1/ai-service/scripts/minimal_alphazero_loop.py#L382-L387)
rejected at or below 30% after 50 games. Under the [iteration 42 thresholds](https://github.com/synaptent/RingRift/blob/7e373bcb517c00d70f3cfb1dafb0af3ce23f8a42/ai-service/scripts/minimal_alphazero_loop.py#L545-L557),
that same 15/50 would have continued, **not** promoted. The final three-player
cutoff fell from 40.1% to 34.1%. Comparing decisions alone can therefore
suggest a change in ability even for identical counts.

The [other boards and player counts](../RESULTS.md#concrete-evidence) offer
no independent confirmation: the first completed Hex8 three-player evaluation
was rejected at 35% over 400 games, and the Square8 four-player snapshot
records no promotions. These are historical verdicts, not a re-score using
another run's thresholds.

## What seat rotation controls

In [staged evaluation](https://github.com/synaptent/RingRift/blob/7e373bcb517c00d70f3cfb1dafb0af3ce23f8a42/ai-service/scripts/minimal_alphazero_loop.py#L670-L740),
with N players the candidate occupies seat `1 + (game_index mod N)`,
starting at index zero.
Every other seat runs the incumbent at the same search budget. This prevents
the candidate from holding multiple seats, a [historical evaluator error](../RESULTS.md).
Checkpoints at 50, 100, 200 and 400 games allow early stopping. The decision
rate is candidate wins divided by decisive games, not games started. Report
draws separately: with no decisive games the code substitutes 0.5, which is
not an observed win rate.

Under equal play, balanced seat exposure and decisive games, the reference
share is 1/3 or 1/4, not 1/2. This is not the promotion threshold: the
iteration 42 code required 33.4% at the four-player final stage, well above
25%. Nor does rotation make every seat equally good.

In iteration 42 the candidate won **48/134, 53/133 and 43/133** in seats
one through three, giving 144 wins in 400 games. The [seat diagnostic](https://github.com/synaptent/RingRift/blob/7e373bcb517c00d70f3cfb1dafb0af3ce23f8a42/ai-service/scripts/lib/model_quality_gate.py#L338-L415)
asks whether those wins are distributed like the same iteration's self-play
wins. Given 68, 70 and 62 self-play wins, it expects 144 × (68, 70, 62) / 200,
or 48.96, 50.40 and 44.64. Passing this check neither measures absolute
strength nor rules out a bias shared by self-play and evaluation.

## Two different uses of Elo

The [training ladder](../../ai-service/scripts/minimal_alphazero_loop.py)
adds an estimate only on promotion. For a decisive win fraction `0 < w < 1`,
`_promotion_elo_delta` compares the odds `w / (1 - w)` with the equal-seat
odds `1 / (N - 1)`. A rejection is not a rating loss. As the
[rating audit](ELO_RATING_DRIFT_AUDIT_2026-05-12.md) explains for two
players, repeatedly beating a changing incumbent is different from measuring
performance against a fixed pool.

In a tournament pool, a player unlikely to win can still decide **which
opponent wins**. This is [kingmaking](../getting-started/AUDIENCE.md).
For example, if two strong players spend moves blocking each other, a weak
third policy can benefit without changing at all. The [baseline repair](https://github.com/synaptent/RingRift/commit/02eb5824358028f0b8720d6bfc7633d307cd6304)
reported random at 1828 and heuristic at 1967 and identified update paths
that bypassed pinning. That report documents drift, not a controlled estimate
of how much kingmaking caused.

The [rating configuration](../../ai-service/app/config/thresholds.py) fixes
recognized random and heuristic baselines at 400 and 1200 respectively.
The [Elo service tests](../../ai-service/tests/unit/training/test_elo_service.py)
illustrate zero rating changes for those opponents. These are reference
values, not measured strengths. Pinning stops the reference from moving;
it cannot remove opponent interactions or calibrate the training ladder.

## What the network learns about losing

A winner-only label cannot distinguish second from last in a four-player
game. The [exporter](../../ai-service/scripts/jsonl_to_npz.py) can instead
encode ordered seat values in `values_mp`. Check how they were produced:
a move-limit cutoff with scores need not be a completed result, and a
winner-only fallback cannot recover a missing order.

[Rank targets](../../ai-service/app/ai/neural_losses.py) give each active
seat a distribution over places. For example, with three active values
`[1, -0.5, -0.5]`, the first seat gets `[1, 0, 0]` and each tied seat gets
`[0, 0.5, 0.5]`. A padded fourth slot is not another competitor. The
[training step](../../ai-service/app/training/train_step.py) can apply
cross-entropy to those distributions alongside the value loss when the
network returns rank probabilities and multiplayer loss is enabled.

Before calling a poor result a regression, check what actually ran:

- The [Hex v4 diagnostic](V4_MULTIPLAYER_DIAGNOSTIC.md) found a rank head
  whose output was not returned and a launcher that did not enable multiplayer
  loss. A retry interrupted before its probe cannot settle the architecture
  question.
- In [Square8 iteration 43](../data/training_runs/2026-04-29/gh200-12_sq8_3p_iter43_shape_mismatch/README.md),
  training stopped on three predictions versus four target slots. That was a
  shape error, not a game loss. The [loss tests](../../ai-service/tests/unit/ai/test_neural_losses.py)
  distinguish inactive padding from a missing active seat.
- A [two-player restart](FV3_QUALITY_GATE_RESUME_NOTE_2026-04-29.md) counted
  50 game outcomes but only one opening. The resulting 100% opening repetition
  vetoed a promotion. This illustrates a denominator error, not evidence that
  it affected these multiplayer games.

## What remains unproven

These records do not establish that kingmaking causes value predictions to
collapse toward their mean, or that predicting ranks improves play. To test
the latter, compare otherwise matched training runs with and without
rank supervision. Verify the actual loss inputs first. Freeze opponents,
rules and search budgets, rotate each policy through complete seat cycles
on matched seeds, and reserve separate games for evaluation after selection.
Report per-seat wins, draws, rank calibration and uncertainty by seed for
three and four players separately. A change in promotion count alone cannot
answer the question.
