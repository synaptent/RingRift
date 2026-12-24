# Replay data quality alerts

Identify the database from `db_name`, then record its source, rules revision, board, player count and scrape time. Preserve the original database. Use a closed snapshot for investigation and keep suspect batches out of new exports pending review.

## Timeout games

`DataQualityTimeoutGames` fires when the count at the move limit remains positive for one minute. Record the reported `limit`. Compare the terminal state, recorded result and termination reason of affected games. A legal win can occur exactly at the limit. Separate those games from truncations and unresolved endings before proposing exclusions. Exclude truncated or non-terminal games at export time (for example, `ai-service/scripts/export_replay_dataset.py --require-completed` or `--max-moves`) instead of deleting rows from the database.

## Other alerts

Each of these [rules](../../monitoring/prometheus/alerts.yml) uses a five-minute hold.

| Alert                      | Trigger                                   | First check                                                                                         |
| -------------------------- | ----------------------------------------- | --------------------------------------------------------------------------------------------------- |
| DataQualityHighDrawRate    | Draw rate above 15%                       | Break draws down by reason and check how many occurred at the move limit.                           |
| DataQualityLowScore        | Quality score below 80                    | Compare schema versions, duplicate IDs and missing outcomes with the previous healthy snapshot.     |
| DataQualitySuspiciousGames | More than 100 games with high move counts | Inspect repeated state sequences and check whether long records contain explicit phase transitions. |

Record the affected counts, denominator and first divergent move if one exists. Send these to the data owner with the snapshot digest. For reconsideration, follow the [training data registry](../../ai-service/TRAINING_DATA_REGISTRY.md) and require both [canonical phase history](../../ai-service/scripts/check_canonical_phase_history.py) and [TypeScript/Python parity](../../ai-service/scripts/check_ts_python_replay_parity.py) evidence. Alert recovery alone cannot establish eligibility.
