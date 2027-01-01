# App Import Audit

Updated: December 28, 2026

## Direct-import review

The [December 27 baseline](../data/code_health_baseline.json) found 17 candidates
under `ai-service/app/`. Nine moved to [historical source](../../ai-service/archive/retired_app/)
with their relative paths preserved; four unreferenced standalone copies were later
removed, leaving five files under `ai-service/archive/retired_app/`. The
[surface contract](../../ai-service/tests/contracts/test_app_surface_area.py)
now caps the remaining set at nine. The snapshot still records the starting point.

### Archived

Each file raises `ImportError` before loading dependencies. These are reference
copies, not an alternate import path. Paths below are relative to the former
`app/` root.

- `ai/neural_net/v6_large.py` and `ai/zobrist.py`: redirects marked for removal
  in Q2 2026. Use `app.ai.neural_net.v5_heavy_large` and `app.core.zobrist`,
  respectively. The underlying implementations and V6 aliases are unchanged.
- `coordination/canonical_model_watchdog.py` and `coordination/pipeline_health_watchdog.py`:
  the names still exist in the daemon registry, but their custom runners in
  `coordination/runners/health_runners.py` only warn and return. Neither runner
  loads the class. No monitoring was switched on or off.
- `utils/exceptions.py`: standalone helper without package exports,
  registrations or supported callers.

Four other archived copies (`coordination/error_handling.py`, `p2p/config_profiles.py`,
`utils/board_type_utils.py`, and `utils/load_throttle.py`) were removed after
verification confirmed zero active callers.

### Retained

- `ai/unified_factory.py`: the neural-net package resolves
  `UnifiedNeuralNetFactory` by module name for tournaments.
- `config/constants.py` and `config/training_targets.py`: documented configuration
  interfaces in `docs/CONFIG_SOURCES.md` and `app/config/training_targets.yaml`
  within the AI service.
- `core/registry_base.py`: SQLite registry infrastructure; database work is excluded.
- `training/board_hyperparams.py`, `training/npz_atomic_writer.py`,
  `training/npz_model_validation.py` and `training/train_data_validation.py`:
  retained under the [supported training boundary](../data/ai_surface_manifest.json).

- `training/unified_curriculum_service.py`: no user, no test. It was not in the first
  review because `app/training/__init__.py` imported it and then dropped its names.
  That import is gone since January 1, 2027. Whether to archive it is still open.

### Reproducing the review

From the repository root, run `npm run ai:surface:check` and
`python3.11 scripts/code_health_baseline.py --stdout` for the supported paths and
the direct-import list. The broader report below includes entry points and
local imports. It skips archived code; the baseline uses all tracked Python
importers in the AI service. The two counts are not interchangeable.

```bash
python ai-service/scripts/audit_import_graph.py --include-local-imports --report zero-inbound --max-depth 0
```

Check module names, files and symbols against lazy exports, daemon runners,
scripts, tests, manifests and workflows before retiring a candidate. Neither
static scan can rule out external consumers.

## Phase 17 history (April 2026)

### Method

Commands used:

```bash
cd ai-service && PYTHONPATH=. python scripts/audit_import_graph.py --module-prefix app --report zero-inbound
cd ai-service && PYTHONPATH=. python scripts/audit_import_graph.py --module-prefix app.coordination --report cycles --max-depth 8
```

The new `scripts/audit_import_graph.py` script resolves:

- absolute imports
- relative imports
- `from package import submodule` imports
- inbound references across `app/`, `scripts/`, and `tests/`

This avoids the false positives produced by grep-only or absolute-import-only scans.

### Dead Files Removed

The only clearly dead files found during the Phase 17 pass were embedded test modules under `app/` that were neither imported nor discovered by the active test suite:

- `ai-service/app/coordination/hashgraph/tests/__init__.py`
- `ai-service/app/coordination/hashgraph/tests/test_consensus.py`
- `ai-service/app/coordination/hashgraph/tests/test_dag.py`
- `ai-service/app/coordination/hashgraph/tests/test_evaluation_consensus.py`
- `ai-service/app/coordination/hashgraph/tests/test_event.py`
- `ai-service/app/coordination/hashgraph/tests/test_gossip_ancestry.py`
- `ai-service/app/coordination/hashgraph/tests/test_promotion_consensus.py`

The April 16 surface-area pass removed the 20 largest direct-unimported `app/`
modules after checking for direct imports, test-only imports, and daemon dynamic
instantiation paths:

- `ai-service/app/ai/entropy_mcts.py`
- `ai-service/app/ai/gumbel_engine.py`
- `ai-service/app/ai/marl_framework.py`
- `ai-service/app/ai/tensor_tree.py`
- `ai-service/app/config/daemon_thresholds.py`
- `ai-service/app/config/registry.py`
- `ai-service/app/config/schema.py`
- `ai-service/app/coordination/atomic_leadership.py`
- `ai-service/app/coordination/model_registry_daemon.py`
- `ai-service/app/coordination/resilience_orchestrator.py`
- `ai-service/app/coordination/training_data_resolver.py`
- `ai-service/app/coordination/unified_data_catalog.py`
- `ai-service/app/coordination/unified_health.py`
- `ai-service/app/core/initializable.py`
- `ai-service/app/core/locking.py`
- `ai-service/app/core/task_spawner.py`
- `ai-service/app/distributed/ssh_connection_manager.py`
- `ai-service/app/distributed/subscription_registry.py`
- `ai-service/app/rules/lazy_state.py`
- `ai-service/app/training/tier_calibrator.py`

`UNIFIED_DATA_CATALOG` remains a deprecated daemon type, but its runner is a
no-op and does not import the deleted implementation file.

The April candidate list was provisional. The December review above supersedes it.
