/** A new human game with a committed, unconsumed rating job. */
export function pendingRating(winnerId: string | null = 'player1', maxPlayers = 2) {
  return {
    status: 'completed',
    isRated: true,
    maxPlayers,
    winnerId,
    player1Id: 'player1',
    player2Id: 'player2',
    player3Id: maxPlayers === 3 ? 'player3' : null,
    player4Id: null,
    gameState: {
      result: winnerId
        ? { reason: 'resignation', winner: winnerId === 'player1' ? 1 : 2 }
        : { reason: 'draw' },
    },
    ratingJob: { gameId: 'game1' },
  };
}
