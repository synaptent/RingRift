# Root Scripts

This directory mixes supported operational scripts with one-off debugging and analysis tools. If you are new to the repo, start with the scripts below and treat most `debug*`, `analyze*`, and one-shot drill scripts as investigation tooling rather than stable entrypoints.

For Python training/runtime operations inside `ai-service`, also read [ai-service/scripts/README.md](/ai-service/scripts/README.md).

## Essential Scripts

### Development and local setup

- [`play_local_demo.sh`](/scripts/play_local_demo.sh)
  Opens the fastest reviewer demo: anonymous Human-vs-AI sandbox via `npm run play`.
  Use `npm run play:full` to include Postgres, Redis, and the backend.

- [`bootstrap_ai.sh`](/scripts/bootstrap_ai.sh)
  Bootstraps the local AI-service environment and common prerequisites.

- [`dev_doctor.ts`](/scripts/dev_doctor.ts)
  Run `npm run doctor` or `npm run dev:doctor` after installing dependencies.
  A missing database URL or unavailable Redis produces a warning. A configured
  database that fails its read-only query produces an error. Set
  `DEV_DOCTOR_CHECK_AI_SERVICE=true` to include the AI health endpoint.
  `--strict` requires Python and skips all service probes. `--json` emits a
  single report with check names, statuses and remedies. Failures exit with 1.
  Use `npm run --silent doctor -- --json --strict` for JSON without the npm banner.

- [`dev-db.sh`](/scripts/dev-db.sh)
  Starts or manages the local development database workflow.

### Test and parity gates

- [`run-tests-with-timeout.sh`](/scripts/run-tests-with-timeout.sh)
  Canonical top-level TypeScript/Jest timeout wrapper.

- [`run-python-tests-with-timeout.sh`](/scripts/run-python-tests-with-timeout.sh)
  Timeout wrapper for the Python test suite.

- [`run-python-contract-tests.sh`](/scripts/run-python-contract-tests.sh)
  Focused Python contract/parity test runner.

- [`check_supported_path.sh`](/scripts/check_supported_path.sh)
  Quick supported-path health check across the current stack.

- [`run-ts-python-parity-metric.ts`](/scripts/run-ts-python-parity-metric.ts)
  TS↔Python parity metric runner.

- [`check-parity-metrics.ts`](/scripts/check-parity-metrics.ts)
  Parity regression check/reporting helper.

### Contract vectors and fixtures

- [`generate-orchestrator-contract-vectors.ts`](/scripts/generate-orchestrator-contract-vectors.ts)
  Generates orchestrator contract vectors.

- [`generate-extended-contract-vectors.ts`](/scripts/generate-extended-contract-vectors.ts)
  Generates extended rule/engine contract vectors.

- [`generate-meta-move-vectors.ts`](/scripts/generate-meta-move-vectors.ts)
  Generates meta-move vector fixtures.

- [`generate-golden-fixtures.ts`](/scripts/generate-golden-fixtures.ts)
  Produces canonical golden fixture artifacts.

- [`curate-golden-fixtures.ts`](/scripts/curate-golden-fixtures.ts)
  Curates and normalizes golden fixtures for stable reuse.

### Operational checks and deployment

- [`deploy-staging.sh`](/scripts/deploy-staging.sh)
  Staging deployment entrypoint.

- [`teardown-staging.sh`](/scripts/teardown-staging.sh)
  Tears down the staging environment cleanly.

- [`cluster-update.sh`](/scripts/cluster-update.sh)
  Cluster update helper for shared runtime changes (updates remote git
  checkouts and syncs `ai-service/` code via `rsync` without `--delete`, leaving
  remote game files and untracked data intact). Because `rsync` runs without
  `--delete`, program files removed from the repository stay on those computers,
  including old scripts that delete games.

- [`validate-deployment-config.ts`](/scripts/validate-deployment-config.ts)
  Static validation for deployment config integrity.

- [`validate-monitoring-configs.sh`](/scripts/validate-monitoring-configs.sh)
  Verifies monitoring config health before rollout.

- [`cluster_alerting.sh`](/scripts/cluster_alerting.sh)
  Alerting/bootstrap helper for cluster monitoring.

### Product and runtime checks

- [`product_smoke_test.sh`](/scripts/product_smoke_test.sh)
  High-level product smoke test entrypoint.

- [`refresh_experiment_status.py`](/scripts/refresh_experiment_status.py)
  Builds `docs/data/experiment_status.json` from the fleet manifest, result
  snapshot, and optional live status snapshots so public claims can cite
  concrete evidence paths and fields.

- [`refresh_results_artifacts.py`](/scripts/refresh_results_artifacts.py)
  Refreshes `docs/data/results_snapshot.json` and generated result SVGs from
  verified local histories. See [Results](/docs/RESULTS.md) for the bundle format.

- [`replay-db-healthcheck.ts`](/scripts/replay-db-healthcheck.ts)
  Replay database health probe.

- [Empty database cleanup](/scripts/cleanup-empty-selfplay-dbs.ts) and
  [mid-game opening cleanup](/scripts/cleanup-bad-selfplay-dbs.ts)
  Both commands preview by default, including the empty database command that
  previously deleted files with no arguments. `--dry-run` also previews.
  Stop writers, inspect the list and back up the files before using `--delete`
  alone. One mid-game opening among the 25 most recent games can flag a **whole
  database**. Neither command removes SQLite sidecars or databases with sidecars.

- [`rules-health-report.sh`](/scripts/rules-health-report.sh)
  Rules/engine health report helper.

- [`prometheus_metrics.sh`](/scripts/prometheus_metrics.sh)
  Metrics collection/export helper.

- [`prometheus_p2p_exporter.py`](/scripts/prometheus_p2p_exporter.py)
  P2P-specific metrics exporter.

## Everything Else

Most remaining root scripts are one of:

- debugging probes
- operational drills
- historical analysis scripts
- fixture generation variants
- incident-specific cleanup helpers

Do not assume those scripts are on the supported path unless they are listed above or referenced by a current runbook or architecture document.
