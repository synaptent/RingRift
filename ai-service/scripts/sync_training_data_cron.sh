#!/bin/bash
# Automated training data sync from GPU cluster
# Run via cron: */15 * * * * /path/to/sync_training_data_cron.sh
#
# Configuration: Set SYNC_HOSTS in config/sync_hosts.env or as environment variables
# Example:
#   SYNC_PRIMARY_HOST=ubuntu@gpu-primary
#   SYNC_FALLBACK_HOST=ubuntu@gpu-secondary

set -e
cd "$(dirname "$0")/.."

LOG_FILE="logs/sync_cron.log"
TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

# Load hosts from config file if exists
if [ -f "config/sync_hosts.env" ]; then
  source config/sync_hosts.env
fi

# Default to placeholder hosts if not configured
SYNC_PRIMARY_HOST="${SYNC_PRIMARY_HOST:-ubuntu@gpu-primary}"
SYNC_FALLBACK_HOST="${SYNC_FALLBACK_HOST:-}"

echo "[$TIMESTAMP] Starting data sync..." >> "$LOG_FILE"
echo "[$TIMESTAMP] Using unified_data_sync.py --once" >> "$LOG_FILE"
if python3 scripts/unified_data_sync.py --once >> "$LOG_FILE" 2>&1; then
  echo "[$TIMESTAMP] Unified sync succeeded" >> "$LOG_FILE"
  exit 0
fi
# No other way to copy databases here: rsync alone doesn't compare them with the ones we have
echo "[$TIMESTAMP] Unified sync failed, no databases copied" >> "$LOG_FILE"

# Sync MCTS data if available
mkdir -p data/selfplay/mcts_cluster
for ssh_host in "$SYNC_PRIMARY_HOST" "$SYNC_FALLBACK_HOST"; do
  [ -z "$ssh_host" ] && continue
  rsync -avz --checksum --timeout=60 $ssh_host:~/ringrift/ai-service/data/selfplay/mcts_*/games.jsonl \
    data/selfplay/mcts_cluster/ >> "$LOG_FILE" 2>&1 && break || true
done

echo "[$TIMESTAMP] Sync complete" >> "$LOG_FILE"
