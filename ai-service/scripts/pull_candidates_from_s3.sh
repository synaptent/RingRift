#!/bin/bash
# pull_candidates_from_s3.sh — Pull fresh candidates from S3 to coordinator
#
# Runs every 10 minutes on the coordinator (mac-studio). Pulls candidate
# models uploaded by Lambda nodes, making them available for gauntlet
# evaluation by the evaluation daemon.
#
# Mar 19, 2026: Created as the coordinator-side complement to
# push_candidates_to_s3.sh. Together they form a reliable S3-mediated
# candidate flow that doesn't depend on P2P rsync or event chains.

set -euo pipefail

export PATH="/opt/homebrew/bin:$PATH"

source "$(dirname "${BASH_SOURCE[0]}")/lib/s3_switch.sh"
if ! s3_enabled; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Nothing to do, as RINGRIFT_S3_ENABLED is off"
    exit 0
fi

S3_BUCKET="${RINGRIFT_S3_BUCKET:-ringrift-models-20251214}"
S3_PREFIX="consolidated/models"
MODELS_DIR="${RINGRIFT_AI_PATH:-$HOME/Development/RingRift/ai-service}/models"
LOCK_FILE="/tmp/ringrift-s3-pull.lock"

# Prevent concurrent runs. On Linux "stat -f" prints text about the file system before it fails, so "-c" comes first.
if [ -f "$LOCK_FILE" ]; then
    lock_age=$(( $(date +%s) - $(stat -c %Y "$LOCK_FILE" 2>/dev/null || stat -f %m "$LOCK_FILE" 2>/dev/null || echo 0) ))
    if [ "$lock_age" -lt 300 ]; then
        exit 0
    fi
    rm -f "$LOCK_FILE"
fi
touch "$LOCK_FILE"
trap "rm -f $LOCK_FILE" EXIT

pulled=0
for config in hex8_2p hex8_3p hex8_4p hexagonal_2p hexagonal_3p hexagonal_4p square19_2p square19_3p square19_4p square8_2p square8_3p square8_4p; do
    # Every training has a file of its own (candidate_<config>_job-<id>.pth). Take the newest one.
    newest=$(aws s3 ls "s3://$S3_BUCKET/$S3_PREFIX/candidate_${config}" 2>/dev/null \
        | grep -E " candidate_${config}(_job-[A-Za-z0-9-]+)?\.pth$" | sort | tail -n 1) || true
    [ -z "$newest" ] && continue
    s3_size=$(echo "$newest" | awk '{print $3}')
    name=$(echo "$newest" | awk '{print $4}')
    s3_path="s3://$S3_BUCKET/$S3_PREFIX/$name"
    local_path="$MODELS_DIR/$name"

    # Get local size
    local_size=0
    [ -f "$local_path" ] && local_size=$(stat -c %s "$local_path" 2>/dev/null || stat -f %z "$local_path" 2>/dev/null || echo 0)

    # An old name without a job is used again, so a newer model can have the same size
    newer=false
    if [ "$name" = "candidate_${config}.pth" ] && [ -f "$local_path" ]; then
        s3_time=$(echo "$newest" | awk '{print $1, $2}')
        [[ "$s3_time" > "$(date -r "$local_path" '+%Y-%m-%d %H:%M:%S')" ]] && newer=true
    fi

    # Pull if different. The aws command gives the file the time that it has in S3.
    if [ "$s3_size" != "$local_size" ] || $newer; then
        if aws s3 cp "$s3_path" "$local_path" --quiet 2>/dev/null; then
            pulled=$((pulled + 1))
        fi
    fi
done

if [ "$pulled" -gt 0 ]; then
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) Pulled $pulled fresh candidates from S3"
fi
