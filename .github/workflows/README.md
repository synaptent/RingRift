# CI/CD Pipeline Documentation

## Overview

RingRift uses a comprehensive CI/CD pipeline to ensure code quality, automated testing, and reliable deployments. The pipeline runs on every push and pull request to the `main` and `develop` branches.

## Pipeline Stages

### 1. Lint (Code Quality Check)

**Purpose**: Ensures code follows consistent style guidelines and best practices.

**What it does**:

- Runs ESLint on all TypeScript files
- Checks for code quality issues, potential bugs, and style violations
- Fails the build if any linting errors are found

**Command**: `npm run lint`

**Fix locally**: `npm run lint:fix`

### 2. Type Check (TypeScript Validation)

**Purpose**: Validates TypeScript types across the entire codebase.

**What it does**:

- Type checks server code (`tsconfig.server.json`)
- Type checks client code (`tsconfig.client.json`)
- Ensures no type errors exist
- Does not emit JavaScript files (--noEmit flag)

**Commands**:

- Server: `npx tsc --noEmit -p tsconfig.server.json`
- Client: `npx tsc --noEmit -p tsconfig.client.json`

### 3. Test (Automated Testing)

**Purpose**: Runs the full test suite with coverage reporting.

**What it does**:

- Executes all unit and integration tests, split into five parts that run at the same time
- Merges the coverage of the parts into one report (`scripts/merge_lcov.py`)
- Uploads coverage to Codecov (optional)
- Archives coverage reports as artifacts
- Doesn't fail on low coverage: GitHub sets the thresholds to 0

**Command**: `npm run test:ci -- --shard=1/5` (then `2/5` up to `5/5`)

On your own computer, `npm run test:ci` does fail below the thresholds in `jest.config.js`.

**Coverage Artifacts**:

- Available in GitHub Actions for 7 days
- Downloadable HTML report
- LCOV format for external tools

### 4. Build (Production Build)

**Purpose**: Ensures the application can be built successfully.

**What it does**:

- Compiles TypeScript server code
- Builds optimized client bundle with Vite
- Archives build artifacts
- Only runs if lint, typecheck, and test pass

**Commands**:

- `npm run build:server`
- `npm run build:client`

**Build Artifacts**:

- Available in GitHub Actions for 7 days
- Contains compiled server and client code

### 5. Quality Gate (Final Check)

**Purpose**: Final approval step ensuring all quality checks passed.

**What it does**:

- Confirms all previous stages succeeded
- Provides clear success message

## Pre-commit Hooks

After `npm install`, the Git hook `.husky/pre-commit` runs before every commit. In a new worktree it doesn't run by itself,
see [CONTRIBUTING.md](/CONTRIBUTING.md#commit-hook).

### What runs on pre-commit:

1. **Protected files**
   - Warns if the commit changes files that need extra checks
   - Doesn't stop the commit

2. **Lint-Staged**
   - Runs ESLint with auto-fix on staged `.ts` and `.tsx` files
   - Runs Prettier on staged TypeScript, JSON, Markdown and YAML files
   - Only processes files being committed

3. **Type Check**
   - Runs `tsc --noEmit` if the commit contains a TypeScript file
   - Covers the server and shared code, but not the client

The hook runs no tests and doesn't check Python.

### Skipping Pre-commit Hooks

**Not recommended**, but in emergencies:

```bash
git commit --no-verify -m "Emergency fix"
```

## Local Development Workflow

### Before Committing

```bash
# Run all quality checks locally
npm run lint          # Check code style
npm run lint:fix      # Fix code style issues
npm test             # Run all tests
npm run test:coverage # Run tests with coverage
npm run build        # Ensure build works
```

### Recommended Git Flow

```bash
# 1. Create feature branch
git checkout -b feature/my-feature

# 2. Make changes
# ... edit files ...

# 3. Stage changes
git add .

# 4. Commit (pre-commit hooks run automatically)
git commit -m "feat: add new feature"

# 5. Push to remote
git push origin feature/my-feature

# 6. Create pull request
# CI/CD pipeline runs automatically
```

## CI/CD Best Practices

### 1. Write Tests First (TDD)

- Create tests before implementing features
- Aim for 80%+ code coverage
- Test edge cases and error scenarios

### 2. Fix Linting Issues

- Don't commit code with linting errors
- Use `npm run lint:fix` to auto-fix issues
- Configure your editor for real-time linting

### 3. Type Safety

- Avoid `any` types
- Use proper TypeScript types
- Fix type errors, don't bypass them

### 4. Small, Focused Commits

- One feature/fix per commit
- Clear, descriptive commit messages
- Follow conventional commits (feat, fix, docs, etc.)

### 5. Green Build

- Ensure all CI checks pass before merging
- Don't merge failing PR

s

- Fix issues promptly

## Troubleshooting CI/CD Issues

### Lint Failures

**Common causes**:

- Unused variables
- Missing semicolons
- Inconsistent formatting

**Fix**:

```bash
npm run lint:fix
git add .
git commit --amend --no-edit
```

### Type Check Failures

**Common causes**:

- Type mismatches
- Missing type definitions
- Incorrect imports

**Fix**:

- Review TypeScript errors carefully
- Add proper types
- Use type assertions only when necessary

### Test Failures

**Common causes**:

- Race conditions
- Incorrect mocks
- Environment issues

**Fix**:

```bash
npm test -- --verbose
npm test -- tests/unit/failing-test.test.ts
```

### Build Failures

**Common causes**:

- Missing dependencies
- Environment variables
- Module resolution issues

**Fix**:

```bash
npm ci                 # Clean install
rm -rf node_modules    # Nuclear option
npm install
npm run build
```

## Coverage Reports

### Viewing Coverage Locally

```bash
npm run test:coverage
open coverage/lcov-report/index.html
```

### Coverage Thresholds

- **Branches**: 80%
- **Functions**: 80%
- **Lines**: 80%
- **Statements**: 80%

These apply when you run the tests yourself. GitHub's run sets them to 0.

### Improving Coverage

1. Identify uncovered code in the HTML report
2. Write tests for uncovered functions/branches
3. Run `npm run test:coverage:watch` for live feedback

## GitHub Actions Configuration

### Workflow File

Location: `.github/workflows/ci.yml`

### Node.js Version

Workflows use the version in `.nvmrc`, through the shared setup action. To change it, update
`.nvmrc` and both `FROM node:` lines in the `Dockerfile` together. The package engine requires
Node.js 22.12+ or 24+:

```yaml
- name: Setup Node toolchain
  uses: ./.github/actions/setup-node
```

### Caching

npm dependencies are cached automatically to speed up builds:

```yaml
with:
  cache: 'npm'
```

### Parallelization

Nearly every job in `ci.yml` starts at once. Each one checks out and builds what it
needs. Only two jobs wait: `test-coverage` for the parts of `test`, and `all-checks`
for every other job.

- `test` splits the Jest suite across five machines with Jest's `--shard`. Each part
  saves its coverage, and `test-coverage` merges the five reports, prints the totals
  and uploads the result to Codecov. It fails if a part's report is missing.
- `e2e-tests` splits the functional browser tests across four machines and runs
  the move latency contract on a fifth. Playwright divides the tests, so new
  spec files are included automatically. The browsers install in the background
  from right after the checkout. A later step shows the log and fails the job if the
  install failed. The test servers and the AI service also start during setup, and the
  job fails before the tests if one does not answer. The latency machine needs no AI
  service and no extra fonts, so it skips both installs. Its limits are in
  `tests/e2e/helpers/moveLatency.ts`: one slow move in 36 passes, a delay on
  every move does not. If the first 36 moves break a limit, 36 more are measured
  and decide; the first result then shows as a warning on the run.
- `python-core` runs the top-level `ai-service` test files in three processes, beside
  the comparison of the compiled turn search and the test that stops the AI service
  during a move. Each of the five has its own copy of the checkout, `/tmp` and ports
  (`scripts/run-isolated.sh`). The files are divided by name and every name has a
  place, so new files are included automatically. A process that ends before pytest's
  summary fails the job.
- `python-unit` runs the `ai-service` tests that no other job covers, split across
  fourteen machines by `scripts/run-python-unit-tests.sh`. The script finds the files,
  so new ones are included automatically, and runs each in its own process with an
  empty `/tmp`, a clean checkout and no outside network. A file that
  fails runs once more by itself and must then pass, which gives a warning. Tests
  that already fail are listed, with the reason, in
  `ai-service/tests/known_failures.txt`; to take one off, fix it and delete its line. A change
  that adds a line gets a warning naming the test. A file whose tests were not all
  reached, or a part without files, fails the job. Tests marked `slow`,
  `integration`, `gpu` or `mcts`, and `tests/benchmarks`, are not run.
- `skipped-tests` writes one table on the run's summary page: how many tests passed,
  failed and were skipped, with pytest's reasons, and for Jest, which keeps no reasons,
  the names of the tests. It covers `test`, `ts-parity`, `ts-integration`, `python-core`
  and `python-unit`. The same Jest test can run in more than one of them. It only
  reports (`scripts/skipped_tests_summary.py`).
- `all-checks` waits for every other job in `ci.yml` and fails if any of them did
  not succeed. Add each new job to its `needs` list; a contract test checks this.
- A newer push to a pull request cancels that pull request's older run. Runs on
  `main`, `develop` and the merge queue are never cancelled this way.
- `ci.yml`, `supported-path.yml`, `parity-ci.yml` and `validate-config.yml` also
  accept `merge_group`, so a GitHub merge queue can use them. Turning a queue on, and choosing which
  checks are required, are repository settings.

## Environment Variables

### Required for CI

No environment variables required for basic CI/CD.

### Optional Integrations

- `CODECOV_TOKEN`: For Codecov integration
- Add to GitHub repository secrets if using Codecov

## Maintenance

### Updating Dependencies

```bash
# Check for outdated packages
npm outdated

# Update all dependencies
npm update

# Update specific package
npm install package@latest --save-dev

# After updates, ensure CI passes
npm run test:ci
```

### Updating GitHub Actions

Check for updates to GitHub Actions:

- `actions/checkout`
- `actions/setup-node`
- `codecov/codecov-action`
- `actions/upload-artifact`

## Monitoring

### Build Status

View build status:

- GitHub repository → Actions tab
- Pull request checks
- Commit status badges

### Build History

- Actions tab shows all workflow runs
- Filter by branch, status, or workflow
- Download logs for debugging

## Parity CI Gate (`parity-ci.yml`)

### Purpose

Automatically verifies TS↔Python engine parity on every PR. Fails when semantic divergences are detected.

### What Gets Verified

1. **Replay Parity**: Games from `canonical_square8.db` are replayed through both TS and Python engines
2. **State Comparison**: At each move, compares `currentPlayer`, `currentPhase`, `gameStatus`, and `stateHash`
3. **Divergence Detection**: Any mismatch is reported and causes the workflow to fail

### Trigger Conditions

The workflow runs on every PR to `main` or `develop`, and in a merge queue. It has
no paths filter, so its results can be required: GitHub blocks a PR for as long as
a required check has not reported.

### Running Locally

```bash
# Check reference positions and explicit transitions
node --import tsx tests/scripts/generate_current_turn_reference.ts --check
cd ai-service
PYTHONPATH=. RINGRIFT_FORCE_CPU=1 python -m pytest -q tests/parity/test_full_turn_phase_sequence_parity.py tests/parity/test_hash_parity.py tests/test_ring_order_fingerprint.py
# Replay parity check
PYTHONPATH=. python scripts/check_ts_python_replay_parity.py \
  --db data/games/canonical_square8.db \
  --fail-on-divergence

# Contract vectors + plateau snapshots
PYTHONPATH=. python scripts/run_parity_healthcheck.py --fail-on-mismatch
```

### Related Documentation

- [`docs/PARITY_VERIFICATION_RUNBOOK.md`](../../docs/runbooks/PARITY_VERIFICATION_RUNBOOK.md) - Full parity verification documentation
- `ai-service/TRAINING_DATA_REGISTRY.md` (local-only, gitignored) - Canonical data inventory
- [`AGENTS.md`](../../AGENTS.md) - Section 4 (TS↔Python Parity)

---

## SLO Gate Workflow (`slo-gate.yml`)

### Purpose

Implements automated SLO (Service Level Objective) validation gates for staging deployments and production promotion decisions. Provides automated quality gates based on load test results.

### Trigger Methods

1. **Manual Dispatch** - On-demand validation via GitHub Actions UI
2. **Workflow Call** - Reusable workflow from deployment pipelines
3. **Scheduled** - Nightly production readiness assessment (3:00 AM UTC)

### Gate Types

| Gate Type              | Purpose                            | When to Use                  |
| ---------------------- | ---------------------------------- | ---------------------------- |
| `staging-promotion`    | Validate staging before production | After staging deployment     |
| `production-readiness` | Full production SLO check          | Before production deployment |
| `smoke-test`           | Quick validation                   | Local testing, quick checks  |

### Gate Statuses

| Status        | Meaning                             | CI Behavior              |
| ------------- | ----------------------------------- | ------------------------ |
| `APPROVED`    | All critical + high SLOs passed     | Continues pipeline       |
| `CONDITIONAL` | Critical passed, some high breached | Requires manual approval |
| `BLOCKED`     | One or more critical SLOs breached  | Fails pipeline           |

### Key SLOs Gated

**Critical (Zero Tolerance):**

- Service Availability: ≥99.9%
- Error Rate: ≤0.5% (production) / ≤1% (staging)
- Contract Failures: 0
- Lifecycle Mismatches: 0

**High Priority:**

- API Latency p95: <500ms (production) / <800ms (staging)
- Move Latency E2E p95: <200ms (production) / <300ms (staging)
- AI Response Time p95: <1000ms (production) / <1500ms (staging)

### Running Locally

```bash
# Run SLO gate check on existing results
npm run slo:gate -- --results-file tests/load/results/baseline.json --env staging

# Run full verification pipeline
npm run slo:check

# Run with production thresholds
npm run slo:gate:production -- --results-file tests/load/results/baseline.json --fail-on-breach
```

### Workflow Integration

```yaml
# Use as a reusable workflow
jobs:
  slo-validation:
    uses: ./.github/workflows/slo-gate.yml
    with:
      environment: staging
      gate_type: staging-promotion
```

### Related Documentation

- [`docs/operations/SLO_GATE_CI_RUNBOOK.md`](../../docs/operations/SLO_GATE_CI_RUNBOOK.md) - Full runbook
- [`docs/production/PRODUCTION_VALIDATION_GATE.md`](../../docs/production/PRODUCTION_VALIDATION_GATE.md) - Validation checklist
- [`docs/planning/SLO_THRESHOLD_ALIGNMENT_AUDIT.md`](../../docs/planning/SLO_THRESHOLD_ALIGNMENT_AUDIT.md) - SLO analysis

---

## Future Enhancements

Planned CI/CD improvements:

1. **Deployment Automation**
   - Auto-deploy to staging on `develop` branch
   - Auto-deploy to production on `main` branch releases

2. **Performance Testing**
   - Lighthouse CI for frontend performance
   - Load testing for backend APIs

3. **Security Scanning**
   - Dependency vulnerability scanning
   - SAST (Static Application Security Testing)

4. **Release Automation**
   - Semantic versioning
   - Automated changelog generation
   - GitHub releases

## Monitoring Configuration Validation

### Purpose

Validates Prometheus and Alertmanager configurations to catch misconfigurations before deployment. This prevents invalid configs from causing monitoring outages.

### What Gets Validated

1. **YAML**: every settings and alert file can be read
2. **Prometheus**: `promtool check config`, with the paths the Docker setups use
3. **Alerts**: `promtool check rules` for `alerts.yml`, `alerting-rules.yaml` and `staging-alerts.yml`
4. **Test cases**: `promtool test rules` for `alerts.test.yml`
5. **Alertmanager**: `amtool check-config`

It also names lines that look like a password or key. If Docker isn't running, the script ends with code 2: then promtool and amtool have checked nothing.

### Trigger Conditions

The validation workflow runs when:

- Files in `monitoring/**` are modified
- The validation script `scripts/validate-monitoring-configs.sh` is modified

### Running Locally

```bash
# Using npm script (recommended)
npm run validate:monitoring

# Or run the script directly
./scripts/validate-monitoring-configs.sh

# Options
./scripts/validate-monitoring-configs.sh --help       # Show help
./scripts/validate-monitoring-configs.sh --verbose    # Verbose output
./scripts/validate-monitoring-configs.sh --yaml-only  # YAML only (no Docker)
./scripts/validate-monitoring-configs.sh --docker-only # Requires Docker
```

### Requirements

- **Docker**: Required for full validation (uses official Prometheus/Alertmanager images)
- **Python 3 with PyYAML**: Required for the YAML check

---

**Last Updated**: November 27, 2025
**Maintainer**: RingRift Development Team
