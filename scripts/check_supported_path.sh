#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AI_DIR="$ROOT_DIR/ai-service"
WITH_PRODUCT=false
WITH_CONTRACTS=false

while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-product)
      WITH_PRODUCT=true
      shift
      ;;
    --with-contracts)
      WITH_CONTRACTS=true
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--with-contracts] [--with-product]" >&2
      exit 0
      ;;
    *)
      echo "Usage: $0 [--with-contracts] [--with-product]" >&2
      exit 2
      ;;
  esac
done

if $WITH_CONTRACTS; then
  # These take longer than all other groups together, so they run beside them.
  # Their output is kept apart and printed at the end.
  CONTRACTS_LOG="$(mktemp)"
  (
    cd "$AI_DIR"
    PYTHONPATH=. exec "${PYTHON:-python3}" -m pytest \
      tests/contracts/ \
      tests/unit/coordination/test_infrastructure_quality_contracts.py \
      tests/unit/coordination/test_event_subscription_completeness.py \
      tests/unit/scripts/test_master_loop_profiles.py \
      tests/unit/scripts/test_deploy_minimal_loops.py \
      -q --timeout=120 -p tests.no_cyclic_gc
  ) > "$CONTRACTS_LOG" 2>&1 &
  CONTRACTS_PID=$!
  trap 'kill "$CONTRACTS_PID" 2>/dev/null || true; rm -f "$CONTRACTS_LOG"' EXIT
fi

echo "==> Script smoke"
bash "$ROOT_DIR/scripts/run_proven_experiment.sh" hex8_2p --print-only >/dev/null
bash "$ROOT_DIR/scripts/run_proven_experiment.sh" square8_2p --print-only >/dev/null

echo "==> GitHub workflow guardrails"
python3 "$ROOT_DIR/scripts/check_github_workflows.py"

echo "==> Reviewer surface"
python3 "$ROOT_DIR/scripts/check_reviewer_surface.py"

echo "==> AI supported surface"
python3 "$ROOT_DIR/scripts/check_ai_surface.py"

echo "==> Results evidence"
python3 "$ROOT_DIR/scripts/check_results_evidence.py"

echo "==> TypeScript supported-path gates"
cd "$ROOT_DIR"
npm run test:ts-rules-engine
npm run test:orchestrator-parity
npm run test:coverage:rules-critical

echo "==> Python minimal-loop gates"
cd "$AI_DIR"
PYTHONPATH=. "${PYTHON:-python3}" -m pytest \
  tests/unit/scripts/test_minimal_alphazero_loop.py \
  tests/unit/training/test_train_cli.py \
  -q

echo "==> Python training-contract coverage"
bash "$ROOT_DIR/scripts/check_python_training_contract_coverage.sh"

if $WITH_CONTRACTS; then
  echo "==> Python contract tests (ran beside the groups above)"
  contracts_status=0
  wait "$CONTRACTS_PID" || contracts_status=$?
  cat "$CONTRACTS_LOG"
  if [[ $contracts_status -ne 0 ]]; then
    echo "Python contract tests failed (exit $contracts_status)."
    exit "$contracts_status"
  fi
fi

if $WITH_PRODUCT; then
  echo "==> Product smoke gate"
  bash "$ROOT_DIR/scripts/product_smoke_test.sh"
fi

echo "Supported path checks passed."
