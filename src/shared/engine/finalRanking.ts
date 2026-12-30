/** Final ranking of a finished game from its last position and moves (RR-CANON-R175 to R179). */
import type { GameResult, GameState } from '../types/game';
import type { GameRecord, MoveRecord } from '../types/gameRecord';
import {
  getMarkerCount,
  getTerritoryCount,
  handRingsCountAsEliminated,
} from './aggregates/VictoryAggregate';
import { countRingsInPlayForPlayer, summarizeBoard } from './core';
import { departedSeats } from './departures';
import { endedWithoutRealMove } from './realMoves';
import {
  NEVER_ELIMINATED,
  compareScores,
  rankPlayers,
  type FinalRanking,
  type RankingScore,
} from './rankPlayers';
import { reconstructStateAtMoveWithOptions } from './replayHelpers';

/**
 * Everything the ranking reads, plus every ring on the board, for one position.
 * Some hosts move rings in hand to the eliminated count at a global stalemate
 * (R173) and others leave them, so on a board without stacks only the sum counts.
 */
function fingerprint(state: GameState): string {
  const bare = state.board.stacks.size === 0;
  return JSON.stringify([
    summarizeBoard(state.board),
    [...state.board.stacks].map(([key, stack]) => [key, stack.rings]).sort(),
    state.players
      .map((p) =>
        bare
          ? [p.playerNumber, p.ringsInHand + p.eliminatedRings]
          : [p.playerNumber, p.ringsInHand, p.eliminatedRings]
      )
      .sort((a, b) => a[0] - b[0]),
  ]);
}

/**
 * R175: the turn on which each of `seats` lost its last ring, NEVER_ELIMINATED
 * for a seat that kept one. Several moves in a row by one player are one turn.
 * The game state does not store this, so the recorded moves are replayed.
 * Returns undefined unless they lead to exactly the final position given: a
 * saved game without its moves, or one that began from a custom position, has
 * no known turns.
 */
export function findEliminationTurns(
  final: GameState,
  seats: readonly number[]
): Map<number, number> | undefined {
  const moves = final.moveHistory ?? [];
  if (moves.length === 0) return undefined;
  const turns = new Map<number, number>();
  let turn = 0;
  // `applied` moves have been played. The last of them belongs to the current turn.
  const observe = (state: GameState, applied: number): void => {
    if (applied === 0) return;
    if (applied === 1 || moves[applied - 1].player !== moves[applied - 2].player) turn += 1;
    for (const seat of seats) {
      if (!turns.has(seat) && countRingsInPlayForPlayer(state, seat) === 0) turns.set(seat, turn);
    }
  };
  try {
    const record: GameRecord = {
      id: final.id,
      boardType: final.boardType,
      numPlayers: final.players.length,
      isRated: false,
      ...(final.rngSeed !== undefined && { rngSeed: final.rngSeed }),
      ...(final.rulesOptions && { rulesOptions: final.rulesOptions }),
      players: [],
      outcome: 'abandonment',
      finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
      startedAt: new Date(0),
      endedAt: new Date(0),
      totalMoves: moves.length,
      totalDurationMs: 0,
      moves: moves as unknown as MoveRecord[],
      // The result is already known. Only the board positions are wanted here.
      metadata: {
        recordVersion: '1.0',
        createdAt: new Date(0),
        source: 'online_game',
        tags: ['result_unavailable'],
      },
    };
    const replayed = reconstructStateAtMoveWithOptions(record, moves.length, {
      // The record holds every step, so nothing may be processed automatically.
      skipAutoLineProcessing: true,
      skipSingleTerritoryAutoProcess: true,
      onBeforeMove: observe,
    });
    observe(replayed, moves.length);
    if (fingerprint(replayed) !== fingerprint(final)) return undefined;
  } catch {
    return undefined;
  }
  for (const seat of seats) if (!turns.has(seat)) turns.set(seat, NEVER_ELIMINATED);
  return turns;
}

/**
 * Places for a finished game. `winner` is whoever the engine says won.
 * Departures are read from the moves. `leaver` is a player whose departure ended
 * the game as a host decision, which the moves do not show.
 */
export function finalRanking(
  state: GameState,
  winner: number,
  leaver?: number
): FinalRanking | undefined {
  if (!state.players.some((p) => p.playerNumber === winner)) return undefined;
  const leftAt = new Map<number, number>();
  state.moveHistory?.forEach((m, i) => {
    if (m.type === 'resign' || m.type === 'timeout') leftAt.set(m.player, i);
  });
  if (leaver !== undefined) leftAt.set(leaver, state.moveHistory?.length ?? 0);
  const handCounts = handRingsCountAsEliminated(state) || endedWithoutRealMove(state);
  const scores = state.players.map((p): RankingScore => {
    const left = leftAt.get(p.playerNumber);
    return {
      playerNumber: p.playerNumber,
      territorySpaces: getTerritoryCount(state, p.playerNumber),
      eliminatedRings: p.eliminatedRings + (handCounts ? p.ringsInHand : 0),
      markersOnBoard: getMarkerCount(state, p.playerNumber),
      eliminationTurn:
        countRingsInPlayForPlayer(state, p.playerNumber) > 0 ? NEVER_ELIMINATED : undefined,
      ...(left !== undefined && { leftAt: left }),
    };
  });
  // Replaying a game takes time, and this step is almost never reached.
  const gone = scores.filter(
    (s) => s.playerNumber !== winner && s.eliminationTurn === undefined && s.leftAt === undefined
  );
  const tied = gone.filter((a) => gone.some((b) => a !== b && compareScores(a, b) === 0));
  if (tied.length > 0) {
    const turns = findEliminationTurns(
      state,
      tied.map((s) => s.playerNumber)
    );
    for (const score of tied) score.eliminationTurn = turns?.get(score.playerNumber);
  }
  return rankPlayers(winner, scores);
}

/** Endings the rules define. After any other, places need the player who left. */
const PLAYED_OUT: ReadonlySet<GameResult['reason']> = new Set([
  'ring_elimination',
  'territory_control',
  'last_player_standing',
  'game_completed',
]);

/**
 * The places to publish with a result. Only for 3 and 4 players: with two, the
 * winner says it all. Undefined without a winner, and when a departure that the
 * moves do not show ended the game but `leaver` is not given.
 */
export function rankingForResult(
  state: GameState,
  result: Pick<GameResult, 'reason' | 'winner'>,
  leaver?: number
): FinalRanking | undefined {
  if (state.players.length < 3 || result.winner === undefined) return undefined;
  return PLAYED_OUT.has(result.reason) || leaver !== undefined || departedSeats(state).length > 0
    ? finalRanking(state, result.winner, leaver)
    : undefined;
}
