-- Only new eligible completions enqueue work. Never backfill historical ratings.
CREATE TABLE "game_rating_jobs" (
    "gameId" TEXT NOT NULL,
    "availableAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "game_rating_jobs_pkey" PRIMARY KEY ("gameId"),
    CONSTRAINT "game_rating_jobs_gameId_fkey" FOREIGN KEY ("gameId")
      REFERENCES "games"("id") ON DELETE CASCADE ON UPDATE CASCADE
);
CREATE INDEX "game_rating_jobs_availableAt_gameId_idx" ON "game_rating_jobs"("availableAt", "gameId");
