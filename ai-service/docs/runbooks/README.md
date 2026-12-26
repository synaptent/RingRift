# Runbooks

Operational runbooks for RingRift AI service incidents.

All pages, sorted by problem: [MASTER_RUNBOOK_INDEX.md](MASTER_RUNBOOK_INDEX.md).

`tests/unit/docs/test_runbooks_name_real_commands.py` checks that the scripts, options, addresses and Python names in
these pages exist.

## Quick Reference

### Admin Endpoints

```bash
# Coordinator health
curl -H "X-Admin-Key: $KEY" http://localhost:8001/admin/health/coordinators

# Full system health
curl -H "X-Admin-Key: $KEY" http://localhost:8001/admin/health/full

# Sync coordinator status
curl -H "X-Admin-Key: $KEY" http://localhost:8001/admin/sync/status

# Trigger sync (optional categories: games, training, models)
curl -X POST -H "X-Admin-Key: $KEY" \
  "http://localhost:8001/admin/sync/trigger?categories=games&categories=training"

# Prometheus metrics
curl http://localhost:8001/metrics
```

### Common Commands

```bash
# Check coordinator status
python -c "
from app.coordination.coordinator_base import get_coordinator_registry
print(get_coordinator_registry().get_health_summary())
"

# Check sync status
curl -s http://localhost:8770/sync/status \
  -H "Authorization: Bearer $RINGRIFT_CLUSTER_AUTH_TOKEN" | jq
```

## Related Documentation

- [COORDINATION_SYSTEM.md](../architecture/COORDINATION_SYSTEM.md) - System architecture
- [OPERATIONAL_RUNBOOK.md](../infrastructure/OPERATIONAL_RUNBOOK.md) - General operations
- [CLUSTER_OPERATIONS_RUNBOOK.md](../infrastructure/CLUSTER_OPERATIONS_RUNBOOK.md) - Cluster management
