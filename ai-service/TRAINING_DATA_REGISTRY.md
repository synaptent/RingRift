# Training data registry

No database is currently approved in this checkout. The table lists candidates, not an inventory of local files.
Each promotion requires a closed SQLite snapshot, a matching SHA-256 digest and a successful full run of
`scripts/generate_canonical_selfplay.py`. Keep the summary beside the database. Record the rules revision,
source, model lineage and review date here before changing a row to **canonical**.
Evaluation games, human games, legacy databases and experimental outputs stay outside training.

## March 2026 multiplayer exclusions

The four archived Square8 and Square19 exports for three and four players remain excluded.
Preserve the originals. The file digests in `app/training/training_exclusions.py` follow renamed
copies. The game digests in `app/training/evaluation_ids.py` follow subsets with intact IDs.

- Reserve the 136 evaluation games regardless of the source label. They comprise 100 tournament and 36 gauntlet games.
- The remaining 382 games lack clearance. These include 315 Square8 four-player records found
  only on the self-play list, six also listed elsewhere, 59 Square8 three-player games and two
  Square19 three-player games. The 27 cache entries absent from the data are outside these totals.
- The recovered Square8 four-player database has 313 soak tests and two Gumbel records among
  those 315. None has per-action visits in this copy. Do not infer visits from the played move.

A negative digest lookup cannot clear a file. New IDs, legacy files without IDs and transformed
histories require an independent source and split review. For a replacement, record the closed
snapshot digest, game and ordered move identities, original per-choice search counts, rules and
writer revisions, and output digest. Check full replay, actor and all seat labels, policy encoding,
evaluation disjointness, and the actual training batch. Require independent review before releasing
any unresolved ID. Keep experimental exports out of training and preserve the previous verified
output on a failed build.

## Human games are for review only

- The Node service retains the historical `/api/training-export` URLs for administrators. They cover spectator-visible games explicitly recorded as human versus AI. The review feed removes player names and ratings, marks records ineligible and retains the game ID for investigation. It is unsuitable for publication.
- The Python service requires its administrator key to inspect human-game metadata and historical shadow models. Review lists read closed snapshots without migrating them. Check `skipped_databases` before interpreting totals. A duplicate ID with conflicting review details returns HTTP 409. The win rate covers attributable, decided games only.
- The Python training export and learn-from-game endpoints return HTTP 410 to administrators. Human wins cannot update a shadow model. The old production import registration remains idle even with an old sync flag enabled. No data is fetched, staged or announced for training. Previously staged databases remain excluded.

## Candidate datasets

| Database                    | Board Type | Players | Status           | Gate Summary                          | Notes               |
| --------------------------- | ---------- | ------- | ---------------- | ------------------------------------- | ------------------- |
| `canonical_hex8_2p.db`      | hex8       | 2       | **pending_gate** | db_health.canonical_hex8_2p.json      | Awaiting validation |
| `canonical_hex8_3p.db`      | hex8       | 3       | **pending_gate** | db_health.canonical_hex8_3p.json      | Awaiting validation |
| `canonical_hex8_4p.db`      | hex8       | 4       | **pending_gate** | db_health.canonical_hex8_4p.json      | Awaiting validation |
| `canonical_square8_2p.db`   | square8    | 2       | **pending_gate** | db_health.canonical_square8_2p.json   | Awaiting validation |
| `canonical_square8_3p.db`   | square8    | 3       | **pending_gate** | db_health.canonical_square8_3p.json   | Awaiting validation |
| `canonical_square8_4p.db`   | square8    | 4       | **pending_gate** | db_health.canonical_square8_4p.json   | Awaiting validation |
| `canonical_square19_2p.db`  | square19   | 2       | **pending_gate** | db_health.canonical_square19_2p.json  | Awaiting validation |
| `canonical_square19_3p.db`  | square19   | 3       | **pending_gate** | db_health.canonical_square19_3p.json  | Awaiting validation |
| `canonical_square19_4p.db`  | square19   | 4       | **pending_gate** | db_health.canonical_square19_4p.json  | Awaiting validation |
| `canonical_hexagonal_2p.db` | hexagonal  | 2       | **pending_gate** | db_health.canonical_hexagonal_2p.json | Awaiting validation |
| `canonical_hexagonal_3p.db` | hexagonal  | 3       | **pending_gate** | db_health.canonical_hexagonal_3p.json | Awaiting validation |
| `canonical_hexagonal_4p.db` | hexagonal  | 4       | **pending_gate** | db_health.canonical_hexagonal_4p.json | Awaiting validation |
