# Monitoring Scripts

Python modules for cluster health monitoring and dashboards.

## Modules

| Module                    | Purpose                        |
| ------------------------- | ------------------------------ |
| `dashboard.py`            | Real-time monitoring dashboard |
| `health.py`               | Health check utilities         |
| `health_metrics_smoke.py` | Smoke tests for health metrics |

## Usage

```bash
# Overview of all nodes; ends with 1 if the cluster doesn't answer
python -m scripts.monitor status

# Health report; with --exit-code: 0 healthy, 1 degraded, 2 critical, 3 no answer
python -m scripts.monitor health --exit-code

# Check that the health metrics are there; ends with 1 or 2 if not
python -m scripts.monitor metrics

# Or import directly
from scripts.monitor import dashboard, health
```

## See Also

- `app/monitoring/` - Core monitoring infrastructure
- `app/distributed/cluster_monitor.py` - Cluster-wide monitoring
- `scripts/cluster/cluster_health.sh` - Shell-based health checks
