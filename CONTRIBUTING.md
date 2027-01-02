# Contributing to RingRift

RingRift is both a playable strategy game and a research codebase. The repo contains a large amount of product, rules, AI, training, and operational history, so the first contribution rule is simple:

Work from the supported path first.

If you are new to the project, start here:

1. [README.md](/README.md)
2. [docs/PROJECT_BRIEF.md](/docs/PROJECT_BRIEF.md)
3. [QUICKSTART.md](/QUICKSTART.md)
4. [docs/RESULTS.md](/docs/RESULTS.md)
5. [docs/ARCHITECTURE_OVERVIEW.md](/docs/ARCHITECTURE_OVERVIEW.md)
6. [docs/REPOSITORY_MAP.md](/docs/REPOSITORY_MAP.md)

## What Is Canonical

The project has clear sources of truth.

- Rules semantics:
  - [RULES_CANONICAL_SPEC.md](/RULES_CANONICAL_SPEC.md)
  - [docs/rules/COMPLETE_RULES.md](/docs/rules/COMPLETE_RULES.md)
  - [docs/rules/COMPACT_RULES.md](/docs/rules/COMPACT_RULES.md)
- Executable rules engine:
  - [src/shared/engine](/src/shared/engine)
  - [src/shared/types](/src/shared/types)
- Python parity mirror:
  - [ai-service/app](/ai-service/app)
- Supported training engine:
  - [ai-service/scripts/minimal_alphazero_loop.py](/ai-service/scripts/minimal_alphazero_loop.py)

If TypeScript and Python disagree on rules behavior, TypeScript is authoritative and Python must be fixed to match.

## Supported Contribution Areas

These are the best contribution targets for most engineers:

- web product improvements under [src/client](/src/client) and [src/server](/src/server)
- canonical rules-engine changes under [src/shared/engine](/src/shared/engine)
- Python AI/parity improvements under [ai-service/app](/ai-service/app)
- training-loop and experiment-harness work under [ai-service/scripts](/ai-service/scripts)
- documentation improvements along the supported path

These areas exist but are not the best first stop:

- `ai-service/archive/`
- `docs/archive/`
- older cluster orchestration and daemon surfaces
- internal assistant memory files such as `CLAUDE.md`

## Local Setup

### Web app

**Read this before `npm run db:migrate`:** it changes the database that `DATABASE_URL` names in your shell, and it doesn't read `.env`. The example settings name `ringrift`, which you may already have. The commands below use a separate database, `ringrift_dev`. `npm run play:full` applies migrations to `ringrift` if `DATABASE_URL` isn't set in the shell. See [QUICKSTART.md](/QUICKSTART.md#run-the-web-app) for the details.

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

### AI service

```bash
cd ai-service
./setup.sh
./run.sh
```

`setup.sh` creates the Python environment `ai-service/venv`. Switch it on once in each terminal before you run `python`, `pytest` or a script that uses them. From the repo root:

```bash
source ai-service/venv/bin/activate
```

If you still have an older `ai-service/.venv`, some scripts use that one instead.

For the supported training entry point, use:

```bash
./scripts/run_proven_experiment.sh square8_2p --print-only
```

### Commit hook

`npm install` sets up a Git hook that runs before each commit. It only looks at the files in the commit:

- TypeScript: ESLint and Prettier correct the files, then `tsc --noEmit` checks the types of the server and shared code. It doesn't check the types of the client.
- JSON, Markdown and YAML: Prettier formats the files.

The hook runs no tests and doesn't check Python, so run those checks yourself.

In a new Git worktree the hook doesn't run until you install the packages there, and Git doesn't tell you. `npm install` switches it on. It also sets `core.hooksPath` in the Git settings that all worktrees of your clone share. To leave those settings alone, use this instead:

```bash
npm ci --ignore-scripts
npx prisma generate
git -c core.hooksPath=.husky commit
```

## Change Expectations

### Rules changes

If you change rules semantics:

1. Update the canonical TypeScript engine first.
2. Update Python mirrors second.
3. Keep rule docs in sync.
4. Preserve canonical replay semantics:
   - no silent phase transitions
   - no silent forced eliminations
   - explicit canonical move recording

### Training or parity changes

If you change training or replay validation behavior:

1. Keep TypeScript ↔ Python parity intact.
2. Prefer canonical replay data only.
3. Do not silently reintroduce legacy training artifacts or non-canonical databases.

### Documentation changes

For docs-only changes, prefer tightening the supported public path rather than expanding historical coverage.

## Validation

Run the smallest sensible validation set for the area you changed.

### Documentation-only changes

Usually enough:

```bash
git diff --check
python3 scripts/check_reviewer_surface.py
```

### TypeScript product or rules-engine changes

One test file, or only the tests in it with a matching name:

```bash
npm test -- tests/unit/board.test.ts
npm test -- tests/unit/board.test.ts -t "square8"
```

Core checks:

```bash
npm run test:ts-rules-engine
npm run test:orchestrator-parity
npm run test:coverage:rules-critical
```

If you touched rules, AI integration, WebSocket lifecycle, or backend turn execution, run the heavier gate:

```bash
npm run test:p0-robustness
```

On pull requests GitHub runs `npm run test:ci`, next to other checks. `npm run test:core` is a smaller selection for local use.

### Python AI or training changes

Run focused pytest coverage near the files you changed. Common examples:

```bash
cd ai-service
source venv/bin/activate
PYTHONPATH=. pytest tests/unit/scripts/test_minimal_alphazero_loop.py
PYTHONPATH=. pytest tests/unit/training/test_train_cli.py
```

For replay correctness or parity work, use:

```bash
cd ai-service
source venv/bin/activate
PYTHONPATH=. python scripts/check_ts_python_replay_parity.py --db <path-to-db>
```

## Pull Request Guidance

Good PRs in this repo are narrow and explicit.

- Explain what changed and why.
- State whether the change affects canonical rules, parity, training, or only docs/UI.
- List the exact validation you ran.
- If the behavior is non-obvious, link the relevant rules or architecture docs.
- For supported-path or reviewer-facing changes, run `bash scripts/check_supported_path.sh` with the Python environment switched on.

## Documentation And Reader Experience

If you improve the repo for external readers, prioritize:

- [docs/PROJECT_BRIEF.md](/docs/PROJECT_BRIEF.md)
- [README.md](/README.md)
- [QUICKSTART.md](/QUICKSTART.md)
- [docs/RESULTS.md](/docs/RESULTS.md)
- [docs/ARCHITECTURE_OVERVIEW.md](/docs/ARCHITECTURE_OVERVIEW.md)
- [docs/REPOSITORY_MAP.md](/docs/REPOSITORY_MAP.md)

The goal is not to make every historical subsystem look equally current. The goal is to make the proven path understandable and reproducible.

## Automation Notes

Human contributors can stop here.

If you are using an automation agent, also read:

- [AGENTS.md](/AGENTS.md)
- [src/AGENTS.md](/src/AGENTS.md)
- [ai-service/AGENTS.md](/ai-service/AGENTS.md)
