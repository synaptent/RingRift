# Architecture Overview

This is the entry point for the current `ai-service` architecture.

The supported system is narrower than the historical codebase. Read the documents in this order if you want the current picture rather than the December 2025 planning history.

## Current Runtime

The AI service in [`app/main.py`](/ai-service/app/main.py) chooses the computer players' moves for the website.

No training fleet is running. The GH200 computers of the last one are no longer available, see the
[fleet runbook](/docs/operations/TRAINING_FLEET_RUNBOOK.md). The code still supports the role-based layout recorded on April 16, 2026:

- 5 trainer nodes ran [`minimal_alphazero_loop.py`](/ai-service/scripts/minimal_alphazero_loop.py)
- 2 selfplay-worker nodes ran [`policy_selfplay_worker.py`](/ai-service/scripts/policy_selfplay_worker.py)
- 1 evaluator node ran evaluation services
- all nodes kept P2P active for model sync, health, and coordination

The deployment contract is systemd-managed and role-aware through [`deploy_training_service.sh`](/ai-service/scripts/deploy_training_service.sh).

## Core Data Flow

1. Canonical rules live in the TypeScript engine under [`src/shared/engine`](/src/shared/engine).
2. Python mirrors those rules for replay, training, and parity.
3. Trainers generate canonical `iter_*.npz` artifacts.
4. Selfplay workers generate policy-bearing JSONL, then ingest it into supplemental NPZ shards.
5. Supplemental shards land in trainer supplemental directories without breaking the trainer’s lexical `iter_*.npz` window.
6. At its next combine step, a trainer merges the newest supplemental shards with its own data.

In April 2026, worker shard landing was proven end-to-end.

## Recommended Reading Order

### System shape

- [DAEMON_SYSTEM_ARCHITECTURE.md](/ai-service/docs/architecture/DAEMON_SYSTEM_ARCHITECTURE.md)
- [P2P_ORCHESTRATOR_ARCHITECTURE.md](/ai-service/docs/architecture/P2P_ORCHESTRATOR_ARCHITECTURE.md)
- [TRAINING_LOOPS.md](/ai-service/docs/architecture/TRAINING_LOOPS.md)
- [UNIFIED_DATA_PLANE_DESIGN.md](/ai-service/docs/architecture/UNIFIED_DATA_PLANE_DESIGN.md)

### Coordination and eventing

- [COORDINATION_SYSTEM.md](/ai-service/docs/architecture/COORDINATION_SYSTEM.md)
- [DAEMON_LIFECYCLE.md](/ai-service/docs/architecture/DAEMON_LIFECYCLE.md)
- [HEALTH_MONITORING.md](/ai-service/docs/architecture/HEALTH_MONITORING.md)
- [EVENT_SYSTEM_AUDIT.md](/ai-service/docs/architecture/EVENT_SYSTEM_AUDIT.md)

### AI and model path

- [NEURAL_AI_ARCHITECTURE.md](/ai-service/docs/architecture/NEURAL_AI_ARCHITECTURE.md)
- [MODEL_REGISTRY.md](/ai-service/docs/architecture/MODEL_REGISTRY.md)
- [GPU_MODULES_ARCHITECTURE.md](/ai-service/docs/architecture/GPU_MODULES_ARCHITECTURE.md)

### Sync and distribution

- [SYNC_INFRASTRUCTURE_ARCHITECTURE.md](/ai-service/docs/architecture/SYNC_INFRASTRUCTURE_ARCHITECTURE.md)
- [P2P_ORCHESTRATION.md](/ai-service/docs/architecture/P2P_ORCHESTRATION.md)
- [RESOURCE_MANAGEMENT.md](/ai-service/docs/architecture/RESOURCE_MANAGEMENT.md)

## Historical Material

Many planning and roadmap documents under [`docs/planning`](/ai-service/docs/planning), [`docs/roadmaps`](/ai-service/docs/roadmaps), and [`docs/archive`](/ai-service/docs/archive) are useful historical context, but they do not define the current supported runtime.

Use them for archaeology, not as the source of truth for the live system.
