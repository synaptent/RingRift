import { isDeepStrictEqual } from 'node:util';
import type { Move as SavedMove } from '@prisma/client';
import { readStoredMove } from '../../shared/replay/storedMove';
import { readGameSnapshot, replayMetadata } from './replayMetadata';
import { findAIUserId } from './AIUserService';

// RR-CANON-R180 exchanges live identities, never the original database keys.
export function replaySeat(
  ids: readonly (string | null)[],
  id: string | null | undefined,
  swapped: boolean
): number | undefined {
  if (!id) return undefined;
  const index = ids.indexOf(id);
  if (index < 0) return undefined;
  return swapped && index < 2 ? 2 - index : index + 1;
}

interface Header {
  gameState: unknown;
  status?: string;
  outcome?: string | null;
  finalState?: unknown;
  finalScore?: unknown;
  winnerId?: string | null;
  maxPlayers: number;
  player1Id: string | null;
  player2Id: string | null;
  player3Id: string | null;
  player4Id: string | null;
}

export class HostedHistoryConflict extends Error {}

// The result names the final seat, while winnerId belongs to the
// original account. A bot has no winner FK. Keep both copies consistent
// even for a timeout/resignation before the first checkpoint.
function verifyHostedResult(
  game: Header,
  saved: Record<string, unknown>,
  swapped: boolean,
  empty: boolean,
  recordedTimeoutPlayer?: number,
  departedSeats?: ReadonlySet<number>
) {
  const { status } = game;
  if (!status || !['completed', 'abandoned', 'finished'].includes(status) || saved.result == null)
    return;
  const savedResult = saved.result as { winner?: number; reason?: string };
  const inputs = replayMetadata({ ...game, status });
  const result = 'result' in inputs ? inputs.result : undefined;
  const final = readGameSnapshot(game.finalState);
  if (
    !result ||
    !savedResult.reason ||
    (game.outcome && game.outcome !== (result.reason === 'game_completed' ? 'draw' : result.reason))
  )
    throw new HostedHistoryConflict('Saved outcome disagrees with result');
  const { winner } = result;
  if (
    winner !== savedResult.winner ||
    ('winner' in final && final.winner !== winner) ||
    (winner == null && !['draw', 'abandonment', 'game_completed'].includes(result.reason))
  ) {
    throw new HostedHistoryConflict('Saved winner disagrees with result');
  }
  const seats = [game.player1Id, game.player2Id, game.player3Id, game.player4Id];
  const owner = winner == null ? null : seats[(swapped ? 3 - winner : winner) - 1];
  if (game.winnerId !== undefined && game.winnerId !== owner)
    throw new HostedHistoryConflict('Saved winner disagrees with account');
  // A timeout is external to the board. Unlike a resignation it must
  // belong to the active clock. Only the first seat can expire on turn zero.
  // Only where departures are recorded moves (play-on-v1, or explicit-v2 +
  // r185-v1, using replayMetadata's effective rules) do canonical recorded
  // timeout states advance final.currentPlayer to winner.
  const rules = 'rulesOptions' in inputs ? inputs.rulesOptions : undefined;
  const recordedTimeout =
    rules?.departureProtocol === 'play-on-v1' ||
    (rules?.turnProtocol === 'explicit-v2' && rules.departureProtocol === 'r185-v1');
  const expiredSeat =
    recordedTimeout && recordedTimeoutPlayer !== undefined
      ? recordedTimeoutPlayer
      : empty
        ? 1
        : final.currentPlayer;
  if (result.reason === 'timeout' && expiredSeat === winner)
    throw new HostedHistoryConflict('Timeout winner owned the expired clock');
  // In multiplayer the last clock is only the last departure. Earlier
  // recorded leavers are also ineligible, even if all winner fields agree.
  if (
    result.reason === 'timeout' &&
    recordedTimeout &&
    recordedTimeoutPlayer !== undefined &&
    winner != null &&
    departedSeats?.has(winner)
  )
    throw new HostedHistoryConflict('Timeout winner had already departed');
  // When the others play on, nobody who left can win, however the game ends.
  if (rules?.departureProtocol === 'play-on-v1' && winner != null && departedSeats?.has(winner))
    throw new HostedHistoryConflict('Winner had already departed');
}

/** Only the hosted writer saves the checkpoint and state hash together.
 * Older imports may use a single uploader FK or a coarse moveType. Never
 * reinterpret that format as a checked live session. */
export async function verifyHostedHistory(game: Header, rows: readonly SavedMove[]): Promise<void> {
  const saved = readGameSnapshot(game.gameState);
  const tracked = saved._checkpoint !== undefined || saved._stateHash !== undefined;
  if (!tracked && rows.length) return;
  const rowCheck = tracked
    ? await checkHostedRows(game, rows, saved)
    : { swapped: false, recordedTimeoutPlayer: undefined, departedSeats: undefined };
  try {
    verifyHostedResult(
      game,
      saved,
      rowCheck.swapped,
      rows.length === 0,
      rowCheck.recordedTimeoutPlayer,
      rowCheck.departedSeats
    );
  } catch (error) {
    if (error instanceof HostedHistoryConflict) throw error;
    throw new HostedHistoryConflict('Invalid saved result or score');
  }
}

async function checkHostedRows(
  game: Header,
  rows: readonly SavedMove[],
  saved: Record<string, unknown>
) {
  const mirror = saved.moveHistory;
  if (
    saved._checkpoint !== rows.length ||
    typeof saved._stateHash !== 'string' ||
    !saved._stateHash ||
    (mirror !== undefined && (!Array.isArray(mirror) || mirror.length !== rows.length))
  ) {
    throw new HostedHistoryConflict('Hosted checkpoint length or hash missing or inconsistent');
  }
  const seats = [game.player1Id, game.player2Id, game.player3Id, game.player4Id];
  const legacySeats = saved._legacySeatMoves;
  if (
    legacySeats !== undefined &&
    (!Array.isArray(mirror) ||
      !Array.isArray(legacySeats) ||
      legacySeats.some(
        (n, i) => !Number.isInteger(n) || n <= (legacySeats[i - 1] ?? 0) || n >= rows.length
      ))
  )
    throw new HostedHistoryConflict('Invalid legacy seat list');
  const inferred = new Set<number>(legacySeats);
  const bots = (saved.aiOpponents as { count?: number } | undefined)?.count ?? 0;
  if (!Number.isSafeInteger(bots) || bots < 0 || bots > game.maxPlayers)
    throw new HostedHistoryConflict('Invalid hosted checkpoint roster');
  let system: string | undefined;
  let swapped = false;
  let recordedTimeoutPlayer: number | undefined;
  const departedSeats = new Set<number>();
  let playsOn: boolean | undefined;
  for (const [index, row] of rows.entries()) {
    const n = index + 1;
    const fail = () => new HostedHistoryConflict('Inconsistent hosted checkpoint at move ' + n);
    let data: Record<string, unknown> | null;
    let position: Record<string, unknown> | null;
    let rowIso: string;
    try {
      const parsedData = typeof row.moveData === 'string' ? JSON.parse(row.moveData) : row.moveData;
      const parsedPos = typeof row.position === 'string' ? JSON.parse(row.position) : row.position;
      data =
        parsedData && typeof parsedData === 'object' && !Array.isArray(parsedData)
          ? (parsedData as Record<string, unknown>)
          : null;
      position =
        parsedPos && typeof parsedPos === 'object' && !Array.isArray(parsedPos)
          ? (parsedPos as Record<string, unknown>)
          : null;
      rowIso =
        row.timestamp instanceof Date
          ? row.timestamp.toISOString()
          : typeof row.timestamp === 'string'
            ? row.timestamp
            : '';
    } catch {
      throw fail();
    }
    // Never write back to old rows. The account, mirror and all other fields
    // must still agree, including after a two-player swap.
    if (inferred.has(n)) {
      if (!data || 'player' in data) throw fail();
      data = { ...data, player: replaySeat(seats, row.playerId, swapped) };
    }
    if (
      !data ||
      data.type !== row.moveType ||
      data.moveNumber !== n ||
      row.moveNumber !== n ||
      typeof data.player !== 'number' ||
      !Number.isInteger(data.player) ||
      data.player < 1 ||
      data.player > game.maxPlayers ||
      !rowIso ||
      data.timestamp !== rowIso ||
      !isDeepStrictEqual(
        { from: data.from, to: data.to },
        { from: position?.from, to: position?.to }
      )
    )
      throw fail();
    try {
      readStoredMove({ ...row, moveData: data }, n, game.maxPlayers);
    } catch {
      throw fail();
    }
    if (Array.isArray(mirror)) {
      // Prior releases replaced empty action IDs with the row key on reload.
      const expected = mirror[index] as Record<string, unknown> | undefined;
      const normalized = data.id === '' && expected?.id === row.id ? { ...data, id: row.id } : data;
      if (!isDeepStrictEqual(expected, normalized)) throw fail();
    }
    const movePlayer = data.player as number;
    const seat = swapped ? 3 - movePlayer : movePlayer;
    const owner = seats[seat - 1];
    if (seat > game.maxPlayers - bots) {
      if (owner) throw fail();
      system ??= await findAIUserId();
      if (!system || row.playerId !== system) throw fail();
    } else if (!owner || owner !== row.playerId) throw fail();
    if (data.type === 'swap_sides') {
      if (swapped || game.maxPlayers !== 2 || movePlayer !== 2) throw fail();
      swapped = true;
    }
    // The final move can itself be the departure that ends play (RR-CANON-R185).
    if (data.type === 'resign' || data.type === 'timeout') {
      if (departedSeats.has(movePlayer)) {
        // Leaving is final in play-on games. Resolve the public rules only on
        // a repeat, using the active projection to avoid reading a result here.
        try {
          playsOn ??=
            replayMetadata({ ...game, gameState: saved, status: 'active' }).rulesOptions
              ?.departureProtocol === 'play-on-v1';
        } catch {
          throw fail();
        }
        if (playsOn) throw fail();
      }
      departedSeats.add(movePlayer);
    }
    if (index === rows.length - 1 && data.type === 'timeout') {
      recordedTimeoutPlayer = movePlayer;
    }
  }
  return { swapped, recordedTimeoutPlayer, departedSeats };
}
