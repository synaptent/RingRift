import type { Game, Player } from '../../shared/types/game';

// Waiting replies include the computer reservations, sometimes as legacy
// JSON. Count them as the server does when deciding whether to accept a join.
function reservedSeats(game: Game) {
  try {
    const config = typeof game.gameState === 'string' ? JSON.parse(game.gameState) : game.gameState;
    const count = config?.aiOpponents?.count;
    return typeof count === 'number' && Number.isFinite(count) ? Math.max(0, Math.floor(count)) : 0;
  } catch {
    return 0;
  }
}

// List and detail responses can include just the ID or just the profile.
// Never choose different identities for membership and invitation rights.
export function readHumanSeats(game: Partial<Game>) {
  const seats = [
    [game.player1Id, game.player1?.id],
    [game.player2Id, game.player2?.id],
    [game.player3Id, game.player3?.id],
    [game.player4Id, game.player4?.id],
  ] as const;
  const humanIds: string[] = [];
  for (const [id, profileId] of seats) {
    if (id != null && profileId != null && id !== profileId) return;
    const player = id ?? profileId;
    if (player == null) continue;
    if (typeof player !== 'string' || !player.trim() || humanIds.includes(player)) return;
    humanIds.push(player);
  }
  return { seats, humanIds };
}

export function roomSeats(game: Game, live: readonly Player[] = []) {
  if (!Number.isInteger(game.maxPlayers) || game.maxPlayers < 2 || game.maxPlayers > 4) return;
  const roster = readHumanSeats(game);
  if (!roster) return;
  const { seats, humanIds } = roster;
  // Either roster can arrive first. Never count a computer both as a
  // reservation in the HTTP response and as a player on the socket.
  const liveHumans = live.filter((player) => player.type === 'human').length;
  const humans = Math.max(liveHumans, humanIds.length);
  const computers = Math.max(live.length - liveHumans, reservedSeats(game));
  const filled = Math.min(game.maxPlayers, humans + computers);
  // GET returns null for an empty slot. An omitted slot in a partial
  // response cannot rule out a player who is still on the socket roster.
  const complete = seats
    .slice(0, game.maxPlayers)
    .every(([id, profileId]) => id !== undefined || profileId != null);
  return { hostId: game.player1Id ?? game.player1?.id, humanIds, filled, complete };
}
