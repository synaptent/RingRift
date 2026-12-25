#!/bin/bash
# Deprecated, use unified_data_sync.py. Databases are only copied by programs that compare them first.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ $# -gt 0 ]; then
    echo "[sync_cluster_data] Deprecated, and it takes no options. Nothing was synced; see unified_data_sync.py --help" >&2
    exit 64
fi
echo "[sync_cluster_data] Deprecated; use unified_data_sync.py --once"
exec python3 "$SCRIPT_DIR/unified_data_sync.py" --once
