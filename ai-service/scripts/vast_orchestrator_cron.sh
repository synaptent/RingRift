#!/bin/bash
# Vast.ai instance orchestrator cron job
# Runs every 15-30 minutes to:
# 1. Health check all vast instances
# 2. Maintain P2P network connectivity
# 3. Sync game data from instances with games
# 4. Restart workers on idle/stuck instances
# 5. Send keepalive to prevent idle termination, only if RINGRIFT_PROVIDER_ACTIONS_ENABLED=true
# 6. Update distributed_hosts.yaml with current IPs
#
# Note: this script also starts the P2P program on every running instance. No setting keeps that off.
#
# Cron example (every 15 minutes):
#   */15 * * * * /Users/armand/Development/RingRift/ai-service/scripts/vast_orchestrator_cron.sh

set -e
cd /Users/armand/Development/RingRift/ai-service
source venv/bin/activate 2>/dev/null || true

LOG_FILE="logs/vast_orchestrator_cron.log"
mkdir -p logs

# Rotate log if > 10MB
if [ -f "$LOG_FILE" ] && [ $(stat -f%z "$LOG_FILE" 2>/dev/null || stat -c%s "$LOG_FILE" 2>/dev/null || echo 0) -gt 10485760 ]; then
    mv "$LOG_FILE" "${LOG_FILE}.old"
fi

echo "========================================" >> "$LOG_FILE"
echo "$(date -Iseconds) Vast Orchestrator Starting" >> "$LOG_FILE"

# 1. Keepalive (fast, prevents termination; asks the setting)
echo "$(date -Iseconds) [1/3] Running keepalive..." >> "$LOG_FILE"
timeout 60 python -B scripts/vast_keepalive.py --keepalive-if-allowed >> "$LOG_FILE" 2>&1 || true

# (The P2P sync and lifecycle steps were removed with their deleted scripts.)
# 3. P2P network maintenance (ensure mesh connectivity)
echo "$(date -Iseconds) [2/3] Checking P2P network..." >> "$LOG_FILE"
timeout 120 python -B scripts/vast_p2p_setup.py --check-status >> "$LOG_FILE" 2>&1 || true

# 5. Deploy P2P to any new instances
echo "$(date -Iseconds) [3/3] Deploying P2P to new instances..." >> "$LOG_FILE"
timeout 180 python -B scripts/vast_p2p_setup.py --deploy-to-vast --components p2p >> "$LOG_FILE" 2>&1 || true

echo "$(date -Iseconds) Vast Orchestrator Complete" >> "$LOG_FILE"

# Summary stats
VAST_RUNNING=$(vastai show instances --raw 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); print(sum(1 for i in d if i.get('actual_status')=='running'))" 2>/dev/null || echo "?")
echo "$(date -Iseconds) Summary: $VAST_RUNNING running Vast instances" >> "$LOG_FILE"
