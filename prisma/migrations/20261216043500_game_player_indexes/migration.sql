-- Match the four per-seat history lookups already declared by schema.prisma.
CREATE INDEX IF NOT EXISTS "games_player1Id_idx" ON "games"("player1Id");
CREATE INDEX IF NOT EXISTS "games_player2Id_idx" ON "games"("player2Id");
CREATE INDEX IF NOT EXISTS "games_player3Id_idx" ON "games"("player3Id");
CREATE INDEX IF NOT EXISTS "games_player4Id_idx" ON "games"("player4Id");
