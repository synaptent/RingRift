#!/bin/bash
# Deprecated, use unified_data_sync.py. Databases are only copied by programs that compare them first.

set -e

SCRIPT_DIR="/Users/armand/Development/RingRift/ai-service/scripts"
if [ $# -gt 0 ]; then
    echo "[local_data_sync] Deprecated, and it takes no options. Nothing was synced; see unified_data_sync.py --help" >&2
    exit 64
fi
echo "[local_data_sync] Deprecated; use unified_data_sync.py --once"
exec python3 "$SCRIPT_DIR/unified_data_sync.py" --once
