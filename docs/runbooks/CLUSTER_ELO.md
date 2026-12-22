# Cluster rating alerts

Start with the source and replica timestamps from the same interval. Record the board, player count, rating pool and model identifiers with the incident. Ratings from different pools can differ even when replication is healthy.

## ClusterEloSourceUnreachable

The [alert rule](../../monitoring/prometheus/alerts.yml) fires when `ringrift_cluster_elo_source_reachable` stays at zero for ten minutes. Verify the scrape timestamp and which source the affected node is configured to use. If only one node fails, compare its last successful sync and [connectivity](../../ai-service/docs/runbooks/CLUSTER_CONNECTIVITY.md) with a healthy peer. If all nodes fail, escalate to the source owner.

## ClusterEloDivergence

A maximum difference above 100 points for 30 minutes triggers this alert. Check source reachability first. For matching pools and model IDs, compare result counts, last processed match IDs and the last successful sync. Locate the first missing or duplicate result before interpreting any rating change as a change in playing strength.

Keep both histories intact and flag affected rankings for review. Send the source owner the comparison and [synchronization diagnostics](../../ai-service/docs/runbooks/CLUSTER_SYNCHRONIZATION.md). Confirm fresh source samples and matching histories after recovery, then check that the divergence alert clears.
