# Repository Map

This document is the shortest path through the RingRift repository for a new engineer. It is intentionally opinionated: it separates the supported path from the larger operational and historical surface.

## State Of Every Part

State of 26 December 2026. "Dormant" means that nothing uses it today; that isn't the same as dead. "Loads" means that its modules can be imported, which says little about whether it does its job.

[`scripts/repo_map.py`](/scripts/repo_map.py) counts the numbers and rewrites the table. The last three columns are judgement, kept in [`docs/data/repository_map.json`](/docs/data/repository_map.json).

<!-- parts:start -->

| Part                                                | Files | Code lines | Reached by the live AI server | Imported by no program | Broken imports | Use                                              | Works today?                                                                                                   | Verdict                                                                    |
| --------------------------------------------------- | ----: | ---------: | ----------------------------: | ---------------------: | -------------: | ------------------------------------------------ | -------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------- |
| **Rules engine (TypeScript)**                       |   128 |      46156 |                               |                        |                | Live                                             | Yes (CI on main)                                                                                               | Keep. Source of truth for the rules                                        |
| **Game server**                                     |   132 |      46652 |                               |                        |                | Live                                             | Yes (CI on main)                                                                                               | Keep                                                                       |
| **Web client**                                      |   306 |      76018 |                               |                        |                | Live                                             | Yes (CI on main)                                                                                               | Keep                                                                       |
| **TypeScript tests**                                |  1316 |     417292 |                               |                        |                | CI                                               | Most run in CI; see skipped tests below                                                                        | Keep; repair or remove the skipped ones                                    |
| **Load tests**                                      |    39 |      11837 |                               |                        |                | By hand                                          | All 6 scenarios load; `load:stress` can't start; not run against a server                                      | Keep; repair `load:stress`                                                 |
| **AI server: entry and routes**                     |    30 |      14391 |                            19 |                      0 |              0 | Live                                             | Yes (loads here; CI)                                                                                           | Keep; stop it from loading training and cluster code                       |
| **AI players and networks**                         |   172 |     101046 |                           128 |                     15 |              9 | Live, part dormant                               | Levels 1 to 10 in CI; experimental players only load                                                           | Keep; repair broken imports; sort the experimental players                 |
| **Rules mirror (Python)**                           |    71 |      24211 |                            62 |                      0 |              4 | Live                                             | Yes (parity checks in CI)                                                                                      | Keep                                                                       |
| **Game databases**                                  |    31 |      13747 |                            22 |                      0 |              0 | Live, training                                   | Yes (CI); checks that passed without checking are repaired in PR 908                                           | Keep                                                                       |
| **Training**                                        |   267 |     176396 |                           169 |                     34 |             26 | Minimal loop only; rest dormant                  | Loads; CI tests with made-up data; no training run                                                             | Keep the minimal loop's part; repair or merge the rest                     |
| **Tournaments and ratings**                         |    19 |      13511 |                            16 |                      0 |              1 | Dormant                                          | Loads; CI tests                                                                                                | Repair                                                                     |
| **Cluster coordination (daemons)**                  |   431 |     295767 |                           347 |                     44 |             63 | Dormant, but the live AI server loads part of it | Loads; CI tests; no daemon started                                                                             | Repair the main jobs, merge duplicates, separate from the AI server        |
| **Cluster transfer and sync**                       |    76 |      58020 |                            65 |                      4 |              4 | Dormant                                          | Loads; CI tests; no transfer made                                                                              | Repair; merge duplicates                                                   |
| **Settings and helpers**                            |   105 |      50113 |                            75 |                     14 |              2 | Live                                             | Yes (CI)                                                                                                       | Keep                                                                       |
| **Python monitoring and small tools**               |    22 |       8562 |                             8 |                      3 |              3 | Dormant                                          | Loads                                                                                                          | Check what is used, remove the rest                                        |
| **P2P cluster program**                             |   245 |     155806 |                           225 |                      0 |             63 | Dormant                                          | Loads; CI tests; not started                                                                                   | Repair; some faults need the owner first                                   |
| **Old training loop**                               |     9 |       7621 |                             8 |                      0 |              4 | Dormant                                          | Loads; not started                                                                                             | Decide: repair or archive                                                  |
| **AI service command-line programs**                |   731 |     298215 |                            34 |                      0 |             50 | A few supported, most dormant                    | `--help` works for 495 of 507 programs with options; their jobs are not tested                                 | Repair broken ones, merge doubles, archive one-off tools                   |
| **Archived Python**                                 |    70 |      26839 |                             0 |                      0 |              0 | Archive; one file is linked into live code       | Not checked                                                                                                    | Keep the linked file, review the rest                                      |
| **Python tests**                                    |  1797 |     700041 |                               |                        |                | CI                                               | Most run in CI; see skipped tests below                                                                        | Keep; repair or remove the skipped ones                                    |
| **AI service settings, services, deployment files** |   117 |       1686 |                               |                        |                | Dockerfile live; rest dormant                    | Image built in CI; service files read, not started: several call missing programs, two installers can't finish | Keep the four services of the supported runtime; merge or archive the rest |
| **AI service workflows**                            |     2 |          0 |                               |                        |                | Dead                                             | No: GitHub only reads the top `.github` folder                                                                 | Delete                                                                     |
| **AI service data, models and records**             |   168 |        120 |                               |                        |                | Mixed                                            | Not checked                                                                                                    | Keep; ask the owner before removing any                                    |
| **AI service documents**                            |   317 |          0 |                               |                        |                | Mixed                                            | Many name files that are gone                                                                                  | Correct the how-tos, archive finished plans                                |
| **AI service loose files**                          |    37 |        161 |                               |                        |                | Mixed                                            | Set-up files work; notes and logs are left over                                                                | Archive finished reports, delete old logs                                  |
| **Monitoring**                                      |    26 |          0 |                               |                        |                | Template                                         | Settings read, not run: a template, jobs and addresses have to be filled in                                    | Repair; merge the alert lists that nothing loads                           |
| **Top-level scripts**                               |   113 |      28414 |                               |                        |                | Live, CI                                         | Those used by CI work; all others only parse, and nothing uses some debugging scripts                          | Keep; archive the unused ones                                              |
| **Build, deployment and workflows**                 |    53 |        979 |                               |                        |                | Live                                             | Yes (CI on main), but the production Compose file needs files that aren't here                                 | Keep; repair or delete the production Compose file                         |
| **Small packages**                                  |     8 |        521 |                               |                        |                | By hand                                          | Not run; its tests aren't in CI                                                                                | Keep; add to CI                                                            |
| **Separate AI image**                               |     6 |        231 |                               |                        |                | Dead: its README says it isn't used              | No: its Dockerfile copies a folder that doesn't exist                                                          | Delete, after asking the owner                                             |
| **Documents**                                       |   457 |          0 |                               |                        |                | Mixed                                            | Links of the supported path are checked in CI                                                                  | Correct the how-tos, archive finished plans                                |
| **Loose files**                                     |     9 |        483 |                               |                        |                | Unused                                           | Not checked                                                                                                    | Delete after a check                                                       |

<!-- parts:end -->

Broken imports are places in the code that ask for a module or a name that doesn't exist. Most are inside functions or behind `except ImportError`, so nothing shows until that line runs, or a feature is silently off. They are listed in [`known_broken_imports.txt`](/ai-service/config/known_broken_imports.txt); CI refuses new ones, and the list may only get shorter.

### Worst Known Faults

1. **Checks of recorded games passed without comparing anything.** Seven are repaired in [PR 908](https://github.com/synaptent/RingRift/pull/908). Verdicts stored before that may be wrong.
2. **Promotion checks that didn't check.** `scripts/auto_promote.py` promoted a model although its check that the model fits the board always failed, and `auto_promotion_daemon.py` reported good data quality without looking at the score. Both are repaired in [PR 921](https://github.com/synaptent/RingRift/pull/921).
3. **Results that were lost.** An Elo result that couldn't be stored was never tried again (`app/training/elo_recording.py`), and `evaluation_executor.py` never recorded its gauntlet runs. Both are repaired in [PR 911](https://github.com/synaptent/RingRift/pull/911).
4. **Games that could be lost.** `generate_data.py` replaced the collected samples if it couldn't read the old file, and `selfplay_runner.py` had a path that played a batch and saved none of it. Both are repaired in [PR 912](https://github.com/synaptent/RingRift/pull/912).
5. **Results under the wrong name.** `distributed_gauntlet.py` let a generic player stand in for a missing model, under the model's name; now only the named network plays. `evaluate_ai_models.py` counted a crash as a draw; that is repaired in [PR 913](https://github.com/synaptent/RingRift/pull/913).
6. **Code that stops when it is reached.** 22 uses of names that don't exist, in 13 files. Those that can be repaired safely are in [PR 907](https://github.com/synaptent/RingRift/pull/907).
7. **Broken imports** in 228 places. The old check in CI looked only at imports at the top of files in `app/` and reported that all was well.
8. **The live AI server depends on dormant code.** It loads 373 of our own modules when it starts, 62 of them from cluster coordination and 83 from training, so a fault there can stop the players.
9. **Skipped tests**: 104 TypeScript tests in 46 files, and 263 marks in 121 Python files. Some are right (no graphics card on GitHub), others hide faults. They are still being sorted.
10. **Monitoring settings are a template.** Jobs and addresses have to be filled in, and some rules use figures that no code exports.

### Not Repaired on Purpose

A repair of these would change what a running program does by itself, so the project owner decides first. Please don't just correct the import or the call.

- **Freshness check before training** (`training_executor_actions.py`, `training_data_availability.py`): the name `DataFreshnessChecker` is wrong. Repaired, the training daemon would download data and then train where it now refuses.
- **`scripts/unified_loop/training.py`** is on hold as a whole. Its health check for the machines, its early trigger for fast progress and its temperature schedule are imported from modules that don't exist, so all three are off.
- **`scripts/hot_data_path.py`** calls `evaluate_ai_models.py` with options it doesn't have, so its evaluations fail. Repaired, it could start to promote models.

## Start Here

If you want to understand the project quickly, read these in order:

1. [README.md](/README.md)
2. [QUICKSTART.md](/QUICKSTART.md)
3. [RESULTS.md](/docs/RESULTS.md)
4. [ARCHITECTURE_OVERVIEW.md](/docs/ARCHITECTURE_OVERVIEW.md)
5. [DEVELOPER_GUIDE.md](/docs/DEVELOPER_GUIDE.md)
6. [INDEX.md](/docs/INDEX.md)

## Supported Path

### Canonical rules

- [`src/shared/engine`](/src/shared/engine)
- [`src/shared/types`](/src/shared/types)
- [`RULES_CANONICAL_SPEC.md`](/RULES_CANONICAL_SPEC.md)

This is the rules source of truth.

### Web product

- [`src/client`](/src/client)
- [`src/server`](/src/server)

This is the playable application surface.

### Python parity and AI service

- [`ai-service/app`](/ai-service/app)
- [`ai-service/scripts/check_ts_python_replay_parity.py`](/ai-service/scripts/check_ts_python_replay_parity.py)
- [`ai-service/scripts/ai_inference_smoke.py`](/ai-service/scripts/ai_inference_smoke.py)

This is the path that keeps training and inference aligned with the canonical TS engine.

### Supported training path

- [`scripts/run_proven_experiment.sh`](/scripts/run_proven_experiment.sh)
- [`ai-service/scripts/minimal_alphazero_loop.py`](/ai-service/scripts/minimal_alphazero_loop.py)
- [`ai-service/scripts/deploy_minimal_loops.sh`](/ai-service/scripts/deploy_minimal_loops.sh)
- [`ai-service/scripts/training_status.py`](/ai-service/scripts/training_status.py)

If your goal is to reproduce the current research results, this is the path to follow. No training fleet is running now, see the [fleet runbook](/docs/operations/TRAINING_FLEET_RUNBOOK.md). With a fleet, use `deploy_minimal_loops.sh` for live canaries; it preflights the minimal-loop test slice locally before restarting trainer nodes. During a run, treat `<work-dir>/progress.json` as the live stage-status file and `<work-dir>/metrics.jsonl` as the durable iteration log.

## Useful But Secondary

These surfaces are active and useful, but they are not the first stop for understanding the project:

- [`ai-service/scripts/README.md`](/ai-service/scripts/README.md)
- [`docs/operations`](/docs/operations)
- [`docs/runbooks`](/docs/runbooks)
- [`monitoring`](/monitoring)
- [`tests`](/tests)
- [`ai-service/tests`](/ai-service/tests)

## Legacy Or Operational Surface

These areas are real and increasingly better audited, but they are still not the shortest path to the core system:

- [`docs/archive`](/docs/archive)
- much of [`ai-service/app/coordination`](/ai-service/app/coordination)
- much of [`ai-service/scripts`](/ai-service/scripts) outside the supported path

The important distinction is not “delete versus keep.” It is “source of truth versus support infrastructure.”

## Recommended Reading Order By Goal

### I want to play the game

1. [README.md](/README.md)
2. [QUICKSTART.md](/QUICKSTART.md)
3. [`src/client`](/src/client)
4. [`src/server`](/src/server)

### I want to understand the rules implementation

1. [`RULES_CANONICAL_SPEC.md`](/RULES_CANONICAL_SPEC.md)
2. [`docs/rules/COMPLETE_RULES.md`](/docs/rules/COMPLETE_RULES.md)
3. [`src/shared/engine`](/src/shared/engine)
4. [`ai-service/scripts/check_ts_python_replay_parity.py`](/ai-service/scripts/check_ts_python_replay_parity.py)

### I want to reproduce the training evidence

1. [RESULTS.md](/docs/RESULTS.md)
2. [RESEARCH_SNAPSHOT.md](/docs/RESEARCH_SNAPSHOT.md)
3. [`scripts/run_proven_experiment.sh`](/scripts/run_proven_experiment.sh)
4. [`ai-service/scripts/minimal_alphazero_loop.py`](/ai-service/scripts/minimal_alphazero_loop.py)
5. [`docs/data/training_status.json`](/docs/data/training_status.json)

Use [CURRENT_STATUS.md](/docs/CURRENT_STATUS.md) only if you need the preserved April 10 owner-facing operational memo.

### I want to operate or extend the cluster

Read the supported path first, then move into:

- [`ai-service/scripts/deploy_minimal_loops.sh`](/ai-service/scripts/deploy_minimal_loops.sh)
- [`docs/operations`](/docs/operations)
- [`docs/runbooks`](/docs/runbooks)
- [`ai-service/scripts/training_status.py`](/ai-service/scripts/training_status.py)
- [`ai-service/scripts/training_dashboard.py`](/ai-service/scripts/training_dashboard.py)
- [`ai-service/scripts/fleet_health_check.py`](/ai-service/scripts/fleet_health_check.py)

For active trainer work directories, prefer `progress.json` for live stage status and `metrics.jsonl` for the durable per-iteration record before digging into broader daemon or cluster logs.

## Bottom Line

RingRift is easiest to understand if you treat it as four layers:

1. canonical TypeScript rules
2. playable web app
3. Python AI/parity mirror
4. minimal self-play training loop

The broader coordination and P2P surface is now meaningfully cleaner than it was at the start of Part 3, but it is still secondary to the supported path when you are orienting yourself.
