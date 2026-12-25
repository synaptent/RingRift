# Self-play alerts

Check recent scrape times and the number of completed games first. The [alert rules](../../monitoring/prometheus/alerts.yml) aggregate counters across jobs. Split the underlying records by board, player count, build and seat assignment before drawing conclusions.

## SelfplayLowThroughput

The hourly completion rate has stayed below ten games per hour for an hour. Confirm whether games were scheduled. Compare starts with completions and inspect the oldest unfinished game for progress. Check worker failures, result ingestion delays and [node resource alerts](CLUSTER_HEALTH.md) before requesting more capacity.

## SelfplayHighDrawRate

The one-hour draw fraction has exceeded 50% for 30 minutes. Compare the outcome and completion counter scopes. Inspect recorded termination reasons for time limits, interrupted games and genuine draws. Use the [data quality guide](DATA_QUALITY.md#timeout-games) if many games finish at the same limit.

## SelfplayUnbalancedWinRate

The ratio of the highest to lowest seat win rates over six hours has exceeded two for two hours. Inspect counts for every expected seat, including seats with no wins. The ratio needs a positive denominator, so a missing series or zero wins can hide a problem. Compare reversed seats on matched openings where available.

Give the run owner the affected cohorts, sample counts and first abnormal interval. Verify that expected seats and completions are reporting again and compare the next complete window with the last healthy one.
