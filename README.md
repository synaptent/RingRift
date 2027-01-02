# RingRift

RingRift is a deterministic abstract board game and an AlphaZero-style training project built around it.

## Start here

- [Player](docs/start-here/PLAYER.md) — play without an account, learn the rules or try a [chain capture puzzle](https://ringrift.ai/puzzles).
- [Researcher](docs/start-here/RESEARCHER.md) — check the results, reproduce a run or build an agent.
- [Contributor](docs/start-here/CONTRIBUTOR.md) — set up the project and trace a move through the rules engine.

## What's in the repository

- A playable web app
- The canonical TypeScript rules engine
- A Python mirror for AI and replay checks
- The self-play training loop used to produce the published results

## Why It Is Interesting

RingRift is not just another minimax toy. Moving stacks leaves markers behind, marker lines collapse into territory, and forced eliminations stop players from stalling forever. That creates a game with no randomness, a lot of tactical volatility, and multiplayer dynamics that are harder to model than the usual 2-player board benchmarks.

The strongest evidence so far is narrow but real:

- `hex8_2p`: `1500 -> 2583.9` estimated promotion-ladder Elo, `19` promotions on the v5-heavy + fv3 reference lane
- `square8_2p`: `1500 -> 1782.0` Elo, `5` promotions

These results were measured with the [classic rules](/docs/rules/STANDARD_RULES.md), where knocked-out rings win. New games
are scored by points since December 2026, and strength with those rules has not been measured.

The honest caveat is that the proof is still concentrated in 2-player runs. Multiplayer and larger boards are interesting, but not yet convincingly solved.

For the full evidence and caveats, see [docs/RESULTS.md](/docs/RESULTS.md). For the exact commands, hyperparameters, and archived artifacts, see [docs/REPRODUCIBILITY.md](/docs/REPRODUCIBILITY.md). For the engineering retrospective on what broke and what actually worked, see [docs/LESSONS_LEARNED.md](/docs/LESSONS_LEARNED.md).

If you are reviewing the repository cold, start with [docs/REVIEWER_GUIDE.md](/docs/REVIEWER_GUIDE.md). It separates the supported product/research path from historical and operational surfaces.

The machine-readable boundary for AI/training review is [docs/data/ai_surface_manifest.json](/docs/data/ai_surface_manifest.json). It marks which Python modules and scripts are supported, experimental, or historical so a reviewer does not have to infer that from file count alone.

## What The Game Looks Like

![Live hex8 sandbox board](docs/assets/readme/hex8-sandbox-live.png)

This is a live `hex8` sandbox position from the public web client: compact hex board, stack-building ring placement, local AI opponent, and the sidecar HUD showing turn, score, and ring inventory. It is the most distinctive part of the project, and it already works end to end in the browser.

You win by scoring points for the rings you knock out, by owning enough of the board, or by being the last player who can still
move. [docs/rules/STANDARD_RULES.md](/docs/rules/STANDARD_RULES.md) lists the rings and targets of every board.

## Two-Minute Demo

The fastest way to see the product is the no-account Human-vs-AI sandbox:

```bash
git clone https://github.com/synaptent/RingRift.git
cd RingRift
npm install
npm run play
```

That opens `http://localhost:5173/sandbox?preset=hex8-1h-1ai`, matching the screenshot above. It does not require Docker, Postgres, Redis, or the Python AI service; if backend AI is unavailable, the browser sandbox uses the local AI fallback. To boot the local backend and database too, use:

```bash
DATABASE_URL="postgresql://ringrift:password@localhost:5432/ringrift_dev" npm run play:full
```

**This command changes a database.** Without `DATABASE_URL`, it applies all migrations to the database `ringrift` on
`localhost:5432`, even if `.env` names another one. If you have no `.env`, both play commands create one that names `ringrift`.

## Quick Start: Play The Game

For first contact, prefer `npm run play` above. For the full local development stack:

**Read this before `npm run db:migrate`:** it changes the database that `DATABASE_URL` names in your shell. The example
settings name `ringrift`, which you may already have. The commands below use a separate database, `ringrift_dev`. See
[QUICKSTART.md](/QUICKSTART.md#run-the-web-app) for the details.

```bash
git clone https://github.com/synaptent/RingRift.git
cd RingRift
npm install
cp .env.example .env
docker compose up -d postgres redis
export DATABASE_URL="postgresql://ringrift:password@localhost:5432/ringrift_dev"
npm run db:migrate
npm run db:generate
npm run dev
```

Put the same address in `.env` too. The server reads `.env`, so it then finds this database from a new terminal as well.

Then open:

- client: `http://localhost:5173`
- server: `http://localhost:3000`

If you want the Python AI service running locally too:

```bash
cd ai-service
./setup.sh
./run.sh
```

More setup detail is in [QUICKSTART.md](/QUICKSTART.md).

## Quick Start: Train An AI

The supported training path is the minimal loop in [ai-service/scripts/minimal_alphazero_loop.py](/ai-service/scripts/minimal_alphazero_loop.py).

Example `square8_2p` run, after `./setup.sh`:

```bash
cd ai-service
source venv/bin/activate
export PYTHONPATH=.

python scripts/minimal_alphazero_loop.py \
  --model models/canonical_square8_2p.pth \
  --board-type square8 \
  --num-players 2 \
  --iterations 10 \
  --games-per-iter 100 \
  --selfplay-budget 128 \
  --eval-budget 128 \
  --lr 5e-5 \
  --lr-schedule fixed \
  --train-lr-scheduler none \
  --train-window 3 \
  --work-dir data/minimal_loop_square8_2p
```

That is the same supported loop family used for the published results. Local runs are useful for validation, but the headline Elo improvements came from much longer GH200 cluster runs.

If you want the curated wrapper instead of typing the full command, use this from the repo root, with the same Python
environment switched on:

```bash
./scripts/run_proven_experiment.sh square8_2p --print-only
```

## Quick Start: Evaluate A Checkpoint

To verify that a canonical model loads and plays without running a training
loop, use the quick evaluation wrapper:

```bash
./scripts/run_quick_eval.sh hex8_2p --games 12
```

This runs the canonical neural policy checkpoint against the built-in baseline
heuristic with seat rotation and writes a JSON result under `ai-service/results/`.
It is a smoke/eval path, not a publication-grade Elo estimate. The wrapper
verifies the checkpoint `.sha256` sidecar before running, so public evidence
does not depend on silently loading an unverified model file.

To verify the exact [April quick-eval models](https://github.com/synaptent/RingRift/releases/tag/public-model-artifacts-2026-04-28),
[audit the reconstructed files in a separate folder](docs/REPRODUCIBILITY.md#verify-the-public-quick-eval-models).
These are not the Hex8 fv3 frontier weights.

For the current outsider-facing packaging plan, see
[docs/OUTSIDER_VALUE_ROADMAP.md](/docs/OUTSIDER_VALUE_ROADMAP.md). For the
reusable AlphaZero implementation lessons, see the publication article
[docs/research/SILENT_ALPHAZERO_FAILURES_ARTICLE.md](/docs/research/SILENT_ALPHAZERO_FAILURES_ARTICLE.md)
("Eight silent ways an AlphaZero implementation can lie to you", with a
portable detection-gate checklist) and the repo-internal catalog
[docs/research/SILENT_ALPHAZERO_FAILURES.md](/docs/research/SILENT_ALPHAZERO_FAILURES.md).

## What Is Proven, And What Is Not

What is proven:

- the game is playable end to end in the web app
- `RULES_CANONICAL_SPEC.md` is the canonical rules source of truth; the TypeScript engine implements it
- the Python service mirrors those rules closely enough for replay parity and training
- the minimal self-play loop can produce iterative NN improvement on at least two supported 2-player configurations

What is not proven yet:

- strong multiplayer training results
- large-board training maturity
- a general claim that every RingRift configuration trains well

## Supported Path Through The Repo

See the [documentation index](DOCUMENTATION_INDEX.md) for the reading guides and maintainer references.

Core code directories:

- [`src/shared/engine`](/src/shared/engine): rules engine
- [`src/client`](/src/client): React frontend
- [`src/server`](/src/server): backend host using the shared engine
- [`ai-service/app`](/ai-service/app): Python AI, parity, and replay logic; start with [ai-service/app/README.md](/ai-service/app/README.md)
- [`ai-service/scripts`](/ai-service/scripts): training and validation entrypoints

## Trust-Building Checks

Useful validation commands for the supported path:

```bash
python3 scripts/check_github_workflows.py
python3 scripts/check_reviewer_surface.py
python3 scripts/check_ai_surface.py
python3 scripts/build_reviewer_packet.py --clean
bash scripts/check_supported_path.sh
npm run results:check
```

The `Supported Path` GitHub workflow runs the same core gate and publishes the reviewer packet as a CI artifact.

## What To Ignore At First

RingRift is historically layered. If you are evaluating whether it is interesting, do not start with the entire coordination/orchestration surface.

Treat these as secondary or historical until you need them:

- `docs/archive/`
- `ai-service/archive/`
- legacy coordinator and daemon paths under `ai-service/app/coordination`
- experimental, diagnostic, and broad ops scripts under `ai-service/scripts`

The shortest, most defensible story is: novel game, canonical engine, parity-checked Python mirror, and a minimal loop that really did make at least some models stronger.
