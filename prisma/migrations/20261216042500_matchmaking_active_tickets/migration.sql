-- A player can play, cancel or expire more than once. Protect only
-- live searches. Build the replacement before removing the old index.
-- If a legacy player has both live statuses, fail without deleting data.
BEGIN;
CREATE UNIQUE INDEX "matchmaking_queue_one_active"
    ON "matchmaking_queue" ("userId") WHERE status IN ('searching', 'matching');
DROP INDEX "matchmaking_queue_userId_status_key";
ALTER TABLE "matchmaking_metrics" ALTER COLUMN "outcome" DROP NOT NULL;
COMMIT;
