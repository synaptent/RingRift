#!/bin/bash
# Disk cleanup script for RingRift AI service
# When disk usage exceeds the threshold, removes old logs and lists old model checkpoints
# and a second program folder. Somebody has to look at those before removing them: they can
# be the only copy of a trained model or of games.
set -euo pipefail

THRESHOLD=80  # Trigger cleanup at 80% disk usage
MODELS_DIR="${RINGRIFT_PATH:-/home/ubuntu/ringrift}/ai-service/models"
LOGS_DIR="${RINGRIFT_PATH:-/home/ubuntu/ringrift}/ai-service/logs"

# Get current disk usage percentage
DISK_USAGE=$(df / | tail -1 | awk '{print int($5)}')

echo "[$(date)] Disk usage: ${DISK_USAGE}%"

if [ "$DISK_USAGE" -ge "$THRESHOLD" ]; then
    echo "[$(date)] Disk usage exceeds ${THRESHOLD}%, starting cleanup..."

    # Clean up old log files (keep last 7 days), but nothing whose name shows that it can
    # hold games, such as games.jsonl.log.1, and nothing that was set aside
    if [ -d "$LOGS_DIR" ]; then
        find "$LOGS_DIR" -type f \( -name "*.log" -o -name "*.log.*" \) -mtime +7 \
            ! -iname "*.jsonl*" ! -iname "*.db*" ! -iname "*.sqlite*" ! -ipath "*quarantine*" \
            -delete || echo "[$(date)] Some old logs couldn't be removed"
        echo "[$(date)] Cleaned logs older than 7 days"
    fi

    # Timestamped model checkpoints: *_YYYYMM*_YYYYMM*.pth
    if [ -d "$MODELS_DIR" ]; then
        echo "[$(date)] Checkpoints older than a day, kept:"
        find "$MODELS_DIR" -name "*_202[0-9][0-9][0-9]*_202[0-9][0-9][0-9]*.pth" -mtime +1 \
            -exec du -h {} + || true
    fi

    # A second ai-service directory (common on Vast instances)
    if [ -d "/root/ai-service" ] && [ -d "/root/ringrift/ai-service" ]; then
        echo "[$(date)] Second program folder, kept: $(du -sh /root/ai-service 2>/dev/null || true)"
    fi

    # Final disk usage
    DISK_USAGE_AFTER=$(df / | tail -1 | awk '{print int($5)}')
    echo "[$(date)] Cleanup complete. Disk usage: ${DISK_USAGE_AFTER}%"
    if [ "$DISK_USAGE_AFTER" -ge "$THRESHOLD" ]; then
        echo "[$(date)] Still above ${THRESHOLD}%. Somebody has to look at the disk space."
    fi
else
    echo "[$(date)] Disk usage OK, no cleanup needed"
fi
