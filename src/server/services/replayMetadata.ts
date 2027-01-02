import type { Prisma } from '@prisma/client';
import { readFinalScore, matchesFinalScore } from '../../shared/engine/finalScore';
import type { PlayerRecordInfo } from '../../shared/types/gameRecord';
import type { GameResult, RulesOptions } from '../../shared/types/game';
import { DELETED_USER_DISPLAY_NAME } from '../utils/deletedUsers';

export function readGameSnapshot(data: unknown): Record<string, unknown> {
  if (data == null) return {};
  const value = typeof data === 'string' ? JSON.parse(data) : data;
  if (!value || typeof value !== 'object' || Array.isArray(value))
    throw new Error('Invalid saved game snapshot');
  return value;
}

type SeatId = 'player1Id' | 'player2Id' | 'player3Id' | 'player4Id';
type SeatedGame = Partial<Record<SeatId, string | null>> & {
  status?: string;
  maxPlayers?: number;
  gameState?: unknown;
  finalState?: unknown;
};

/**
 * The people in a finished game whose accounts were removed for good, by seat. The
 * database has emptied their seats, but the saved game still says who sat there.
 * An empty seat without such a person belongs to a computer player.
 */
export function removedPlayers(game: SeatedGame): Map<number, { id: string; username: string }> {
  const removed = new Map<number, { id: string; username: string }>();
  if (!['completed', 'abandoned', 'finished'].includes(game.status ?? '')) return removed;
  const ids = [game.player1Id, game.player2Id, game.player3Id, game.player4Id];
  const seats = ids.slice(0, game.maxPlayers);
  if (seats.every(Boolean)) return removed;

  const saved =
    readGameSnapshot(game.finalState).players ?? readGameSnapshot(game.gameState).players;
  if (!Array.isArray(saved)) return removed;
  type SavedPlayer = { id?: unknown; type?: unknown; playerNumber?: number } | null;
  for (const player of saved as SavedPlayer[]) {
    // After a swap with a computer player, a person has that player's old number.
    // That person's account still has a seat.
    if (player?.type !== 'human' || typeof player.id !== 'string' || ids.includes(player.id))
      continue;
    const seat = player.playerNumber;
    if (seat && seats[seat - 1] === null)
      removed.set(seat, { id: player.id, username: DELETED_USER_DISPLAY_NAME });
  }
  return removed;
}

/**
 * A saved game in which this person is called "Deleted Player", in the form it was
 * saved in: an object, or the text of one. Undefined if there is nothing to change.
 */
export function withoutPlayerName(
  saved: unknown,
  userId: string
): string | Prisma.InputJsonObject | undefined {
  const state = readGameSnapshot(saved);
  if (!Array.isArray(state.players)) return undefined;
  let changed = false;
  const players = (state.players as ({ id?: unknown; username?: unknown } | null)[]).map((p) => {
    if (p?.id !== userId || p.username === DELETED_USER_DISPLAY_NAME) return p;
    changed = true;
    return { ...p, username: DELETED_USER_DISPLAY_NAME };
  });
  if (!changed) return undefined;
  const result = { ...state, players };
  return typeof saved === 'string' ? JSON.stringify(result) : (result as Prisma.InputJsonObject);
}

/** Project only the public replay inputs, never the internal session snapshot. */
export function replayMetadata(game: {
  status: string;
  rngSeed?: number | null;
  gameState?: unknown;
  finalState?: unknown;
  outcome?: string | null;
  finalScore?: unknown;
  maxPlayers?: number;
}) {
  const state = readGameSnapshot(game.gameState);
  const final = readGameSnapshot(game.finalState);
  const source = (state.rulesOptions ?? final.rulesOptions) as RulesOptions | undefined;
  const rulesOptions: RulesOptions = {};
  // The recorded protocol is required to reconstruct a result from the moves.
  // Private turn observations themselves are never replay inputs.
  if (source?.turnProtocol === 'explicit-v2') rulesOptions.turnProtocol = source.turnProtocol;
  if (source?.departureProtocol === 'r185-v1' && source.turnProtocol === 'explicit-v2')
    rulesOptions.departureProtocol = source.departureProtocol;
  if (source?.departureProtocol === 'play-on-v1' && !source.turnProtocol && game.maxPlayers !== 2)
    rulesOptions.departureProtocol = source.departureProtocol;
  if (typeof source?.swapRuleEnabled === 'boolean')
    rulesOptions.swapRuleEnabled = source.swapRuleEnabled;
  if (source?.ringsPerPlayer !== undefined && Number.isInteger(source.ringsPerPlayer))
    rulesOptions.ringsPerPlayer = source.ringsPerPlayer;
  if (source?.lpsRoundsRequired !== undefined && Number.isInteger(source.lpsRoundsRequired))
    rulesOptions.lpsRoundsRequired = source.lpsRoundsRequired;
  if (source?.scoring === 'multiplier') {
    rulesOptions.scoring = source.scoring;
    if (source.pointsTarget !== undefined && Number.isInteger(source.pointsTarget))
      rulesOptions.pointsTarget = source.pointsTarget;
  }
  const claims = ['keep-a-stack', 'stack-at-start', 'any-when-ahead'] as const;
  const claim = claims.find((rule) => rule === source?.territoryClaim);
  if (claim) rulesOptions.territoryClaim = claim;
  const recoveries = ['no-placement', 'empty-hand', 'empty-hand-or-no-stack'] as const;
  const recovery = recoveries.find((rule) => rule === source?.recovery);
  if (recovery) rulesOptions.recovery = recovery;
  if (source?.landTarget === 'alone') rulesOptions.landTarget = source.landTarget;
  if (source?.landSpaces !== undefined && Number.isInteger(source.landSpaces))
    rulesOptions.landSpaces = source.landSpaces;
  if (source?.claimStacks === 'one-player') rulesOptions.claimStacks = source.claimStacks;
  if (source?.territoryRules === 'land-target') rulesOptions.territoryRules = source.territoryRules;
  if (source?.realMoves === 'played') rulesOptions.realMoves = source.realMoves;
  if (source?.leaveRing === 'either' || source?.leaveRing === 'jumps') {
    rulesOptions.leaveRing = source.leaveRing;
    if (source.leftRings === 'safe') rulesOptions.leftRings = source.leftRings;
  }
  const seed = game.rngSeed ?? state.rngSeed ?? final.rngSeed;
  const config = {
    ...(typeof seed === 'number' && Number.isInteger(seed) && { rngSeed: seed }),
    ...(Object.keys(rulesOptions).length > 0 && { rulesOptions }),
  };
  if (!['completed', 'abandoned', 'finished'].includes(game.status)) return config;
  const saved = (state.result ?? final.gameResult ?? state.gameResult) as GameResult | undefined;
  const reason =
    saved?.reason ?? game.outcome ?? (game.status === 'abandoned' ? 'abandonment' : undefined);
  if (!reason) return config;
  const winner = saved?.winner !== undefined ? saved.winner : final.winner;
  if (
    winner != null &&
    (typeof winner !== 'number' ||
      !Number.isInteger(winner) ||
      winner < 1 ||
      winner > (game.maxPlayers ?? 4))
  ) {
    throw new Error('Invalid saved winner seat');
  }
  // Listing and account views only need the outcome. History and export
  // explicitly select finalScore and must reconcile both durable copies.
  let finalScore: GameResult['finalScore'] | undefined;
  if ('finalScore' in game && game.maxPlayers !== undefined) {
    const stored = readFinalScore(game.finalScore, game.maxPlayers);
    const fromResult = readFinalScore(saved?.finalScore, game.maxPlayers);
    if (stored && fromResult && !matchesFinalScore(stored, fromResult))
      throw new Error('Saved score disagrees with result');
    finalScore = stored ?? fromResult;
  }
  return {
    ...config,
    result: { reason, ...(winner !== undefined && { winner }), ...(finalScore && { finalScore }) },
  };
}

/**
 * Hosted bots have a stable id based on the ORIGINAL seat. A swap changes
 * the seat in the engine, not the owner of a previously granted consent.
 * Never project the offer, host id, or internal error into replay data.
 */
export function replayOpponents(
  game: { id: string; maxPlayers: number; gameState: unknown },
  totalMoves: number
): PlayerRecordInfo[] {
  const state = readGameSnapshot(game.gameState);
  const config = state.aiOpponents as
    | { count?: number; difficulty?: number[]; mode?: string; aiTypes?: string[]; aiType?: string }
    | undefined;
  const count = config?.count;
  if (!config || !count) return [];
  if (
    !Number.isInteger(game.maxPlayers) ||
    game.maxPlayers < 1 ||
    !Number.isInteger(count) ||
    count < 1 ||
    count > game.maxPlayers
  )
    throw new Error('Invalid saved opponent count');
  const locals = state._localOpponents;
  const changes = state._opponentChanges;
  if (
    (locals !== undefined && !Array.isArray(locals)) ||
    (changes !== undefined && !Array.isArray(changes))
  )
    throw new Error('Invalid saved opponent metadata');
  const players: PlayerRecordInfo[] = [];
  for (let i = 0; i < count; i++) {
    const playerNumber = game.maxPlayers - count + i + 1;
    const id = 'ai-' + game.id + '-' + playerNumber;
    const difficulty = Array.isArray(config.difficulty) ? config.difficulty[i] : undefined;
    const aiType = (Array.isArray(config.aiTypes) ? config.aiTypes[i] : undefined) ?? config.aiType;
    const changed = changes?.filter((change) => change?.playerId === id) ?? [];
    const local = config.mode === 'local_heuristic' || locals?.includes(id);
    const localAfterMove = config.mode === 'local_heuristic' ? 0 : changed[0]?.afterMove;
    if (
      changed.length > 1 ||
      (changed.length &&
        (!local ||
          !Number.isSafeInteger(localAfterMove) ||
          localAfterMove < 0 ||
          localAfterMove > totalMoves))
    )
      throw new Error('Invalid saved opponent transition');
    players.push({
      playerNumber,
      playerType: 'ai',
      ...(local
        ? {
            username:
              localAfterMove > 0
                ? 'Local AI (after move ' + localAfterMove + ')'
                : 'Local AI (weaker)',
            aiMode: 'local_heuristic' as const,
            ...(difficulty != null && { requestedDifficulty: difficulty }),
            ...(localAfterMove !== undefined && { localAfterMove }),
          }
        : {
            username:
              difficulty != null ? 'AI (Level ' + difficulty + ')' : 'AI Player ' + playerNumber,
            aiMode: 'service' as const,
            ...(difficulty != null && { aiDifficulty: difficulty }),
            ...(typeof aiType === 'string' && { aiType }),
          }),
    });
  }
  if (
    locals?.some((id) => !players.some((p) => id === 'ai-' + game.id + '-' + p.playerNumber)) ||
    changes?.some((change) => !locals?.includes(change?.playerId))
  )
    throw new Error('Unknown saved local opponent');
  return players;
}
