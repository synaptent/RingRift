-- Keep the entire response history while rejecting concurrent open offers.
BEGIN;
CREATE UNIQUE INDEX "rematch_requests_one_pending"
    ON "rematch_requests" ("gameId") WHERE "status" = 'pending';
DROP INDEX "rematch_requests_gameId_status_key";
COMMIT;
