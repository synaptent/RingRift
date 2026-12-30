import { z } from 'zod';
import type { CreateGameRequest, Game, Player } from '../../shared/types/game';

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
  // Older join replies omit capacity. When supplied, empty trailing
  // columns are normal but an occupant there contradicts the room size.
  const { maxPlayers = seats.length } = game;
  if (!Number.isInteger(maxPlayers) || maxPlayers < 2 || maxPlayers > seats.length) return;
  const humanIds: string[] = [];
  for (const [index, [id, profileId]] of seats.entries()) {
    // An omitted ID can come from a profile-only reply. A null ID means
    // the seat is empty, so a profile still attached to it is inconsistent.
    if (id !== undefined && profileId != null && id !== profileId) return;
    const player = id ?? profileId;
    if (player == null) continue;
    if (index >= maxPlayers) return;
    if (typeof player !== 'string' || !player.trim() || humanIds.includes(player)) return;
    humanIds.push(player);
  }
  return { seats: seats.slice(0, maxPlayers), humanIds };
}

// The creation snapshot can be abbreviated. A supplied calibration must
// describe a ladder opponent, never a local substitute or custom engine.
const calibrationSnapshot = z.object({
  calibration: z
    .object({
      isCalibrationGame: z.literal(true).optional(),
      difficulty: z.number().optional(),
    })
    .optional(),
  aiOpponents: z
    .object({
      count: z.number().optional(),
      difficulty: z.array(z.number()).optional(),
      mode: z.literal('service').optional(),
      aiType: z.never().optional(),
      aiTypes: z.tuple([]).optional(),
    })
    .optional(),
});

function matchesCalibration(request: CreateGameRequest, snapshot: unknown) {
  if (!request.isCalibrationGame || snapshot == null) return true;
  const selected = request.aiOpponents;
  if (!selected?.count) return false;
  if (typeof snapshot === 'string') {
    try {
      snapshot = JSON.parse(snapshot);
    } catch {
      return false;
    }
  }
  const result = calibrationSnapshot.safeParse(snapshot);
  if (!result.success) return false;
  const { calibration, aiOpponents } = result.data;
  // The server chooses the highest occupied level when no target is given.
  const levels = selected.difficulty.slice(0, selected.count);
  const target = request.calibrationDifficulty ?? Math.max(...levels);
  const reported = aiOpponents?.difficulty;
  return (
    (calibration?.difficulty === undefined || calibration.difficulty === target) &&
    (aiOpponents?.count === undefined || aiOpponents.count === selected.count) &&
    (!reported || levels.every((level, index) => level === reported[index]))
  );
}

// POST /games returns the inserted row. The creator is the only seated
// human, even when the server starts a full game against computers.
// A short acknowledgement can omit details, but cannot contradict them.
export function matchesCreatedGame(
  request: CreateGameRequest,
  reply: Partial<Game> & { isPrivate?: boolean },
  viewerId: string | undefined
) {
  const roster = readHumanSeats(reply);
  if (!roster) return false;
  const host = reply.player1Id ?? reply.player1?.id;
  if (reply.player1Id !== undefined || reply.player1 !== undefined) {
    if (!host || (viewerId !== undefined && host !== viewerId)) return false;
  }
  if (roster.humanIds.some((id) => id !== host)) return false;

  const full = request.aiOpponents?.count === request.maxPlayers - 1;
  const clock = reply.timeControl;
  return (
    (reply.status === undefined || reply.status === (full ? 'active' : 'waiting')) &&
    (reply.boardType === undefined || reply.boardType === request.boardType) &&
    (reply.maxPlayers === undefined || reply.maxPlayers === request.maxPlayers) &&
    (reply.isRated === undefined || reply.isRated === request.isRated) &&
    (reply.allowSpectators === undefined || reply.allowSpectators === !request.isPrivate) &&
    (reply.isPrivate === undefined || reply.isPrivate === request.isPrivate) &&
    matchesCalibration(request, reply.gameState) &&
    (clock === undefined ||
      (clock?.type === request.timeControl.type &&
        clock.initialTime === request.timeControl.initialTime &&
        clock.increment === request.timeControl.increment))
  );
}

// Already seated invitees can receive an ID alone. If the join supplied
// numbered seats, a different player's seat cannot confirm this viewer.
export function hasMatchingJoinSeat(game: Partial<Game>, viewerId: string | undefined) {
  const roster = readHumanSeats(game);
  if (!roster) return false;
  if (viewerId === undefined) return true;
  const numbered = Object.keys(game).some((key) => /^player[1-4](Id)?$/.test(key));
  if (!numbered) return true;

  return roster.humanIds.includes(viewerId);
}

// The API already checks the game ID and the viewer's seat. A short reply
// can omit the terms. Compare what it supplies to the card the player chose,
// allowing the clock to start and other players to take the remaining seats.
export function matchesPublicOffer(offer: Game, reply: Partial<Game>) {
  const host = offer.player1Id ?? offer.player1?.id;
  const clock = reply.timeControl;
  return (
    (reply.status === undefined || reply.status === 'waiting' || reply.status === 'active') &&
    (reply.allowSpectators === undefined || reply.allowSpectators === true) &&
    (reply.boardType === undefined || reply.boardType === offer.boardType) &&
    (reply.maxPlayers === undefined || reply.maxPlayers === offer.maxPlayers) &&
    (reply.isRated === undefined || reply.isRated === offer.isRated) &&
    (clock === undefined ||
      (clock?.initialTime === offer.timeControl.initialTime &&
        clock.increment === offer.timeControl.increment)) &&
    (!host ||
      (reply.player1Id === undefined && reply.player1 === undefined) ||
      (reply.player1Id ?? reply.player1?.id) === host)
  );
}

export function roomSeats(game: Game, live: readonly Player[] = []) {
  // A card must know its capacity to offer an open seat.
  if (game.maxPlayers === undefined) return;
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
  const complete = seats.every(([id, profileId]) => id !== undefined || profileId != null);
  return { hostId: game.player1Id ?? game.player1?.id, humanIds, filled, complete };
}

/** A different roster or offer needs a fresh decision. Ignore display-only profile changes. */
export function roomSeatKey(game: Game, roster: NonNullable<ReturnType<typeof roomSeats>>) {
  return JSON.stringify([
    roster.hostId,
    roster.humanIds,
    roster.filled,
    game.maxPlayers,
    game.boardType,
    game.isRated === true,
    game.timeControl?.initialTime,
    game.timeControl?.increment,
  ]);
}
