import { evaluateVictory } from '../../shared/engine/aggregates/VictoryAggregate';
import { countRingsInPlayForPlayer, fingerprintGameState } from '../../shared/engine/core';
import { reconstructStateAtMove } from '../../shared/engine/replayHelpers';
import type { GameState } from '../../shared/types/game';
import { moveToMoveRecord, type GameRecord } from '../../shared/types/gameRecord';
import type { SelfPlayGameDetail } from './SelfPlayGameService';

/** Admit only completed board outcomes which survive the client replay format.
 * Truncations, external stops and unverified legacy data remain review-only.
 */
export function verifiedSelfPlayRecord(
  detail: SelfPlayGameDetail,
  state: GameState | null
): GameRecord {
  if (
    !detail.completedAt ||
    !detail.initialState ||
    detail.totalMoves <= 0 ||
    detail.moves.length !== detail.totalMoves ||
    state?.gameStatus !== 'completed' ||
    state.currentPhase !== 'game_over' ||
    state.boardType !== detail.boardType ||
    state.players.length !== detail.numPlayers ||
    state.moveHistory.length !== detail.totalMoves ||
    (state.winner ?? null) !== detail.winner
  ) {
    throw new Error('Self-play replay did not reproduce the recorded terminal result');
  }
  // The board alone does not show a last-player win: the replay counted its rounds.
  const board = evaluateVictory(state);
  const result = board.isGameOver
    ? board
    : { winner: state.winner, reason: 'last_player_standing' as const };
  const reason =
    detail.terminationReason === 'territory' ? 'territory_control' : detail.terminationReason;
  if (
    result.winner !== state.winner ||
    result.reason !== reason ||
    (reason !== 'ring_elimination' &&
      reason !== 'territory_control' &&
      reason !== 'last_player_standing')
  ) {
    throw new Error('Unverified self-play termination reason');
  }

  const finalScore: GameRecord['finalScore'] = {
    ringsEliminated: {},
    territorySpaces: {},
    ringsRemaining: {},
  };
  if (detail.players.length !== detail.numPlayers)
    throw new Error('Incomplete self-play player list');
  for (const player of state.players) {
    const seat = player.playerNumber;
    const summary = detail.players.find((p) => p.playerNumber === seat);
    if (!summary || summary.playerType !== 'ai' || player.type !== 'ai') {
      throw new Error(`Invalid self-play player for seat ${seat}`);
    }
    if (
      (summary.finalEliminatedRings != null &&
        summary.finalEliminatedRings !== player.eliminatedRings) ||
      (summary.finalTerritorySpaces != null &&
        summary.finalTerritorySpaces !== player.territorySpaces)
    ) {
      throw new Error(`Invalid self-play score for seat ${seat}`);
    }
    finalScore.ringsEliminated[seat] = player.eliminatedRings;
    finalScore.territorySpaces[seat] = player.territorySpaces;
    finalScore.ringsRemaining[seat] = countRingsInPlayForPlayer(state, seat);
  }
  const startedAt = new Date(detail.createdAt);
  const endedAt = new Date(detail.completedAt);
  const elapsed = endedAt.getTime() - startedAt.getTime();
  if (
    !Number.isFinite(elapsed) ||
    elapsed < 0 ||
    (detail.durationMs != null && (!Number.isFinite(detail.durationMs) || detail.durationMs < 0))
  ) {
    throw new Error('Invalid self-play timing');
  }
  const record: GameRecord = {
    id: detail.gameId,
    boardType: state.boardType,
    numPlayers: detail.numPlayers,
    isRated: false,
    ...(state.rngSeed !== undefined && { rngSeed: state.rngSeed }),
    ...(state.rulesOptions && { rulesOptions: { ...state.rulesOptions } }),
    players: detail.players.map((p) => ({
      playerNumber: p.playerNumber,
      username: `Player ${p.playerNumber}`,
      playerType: 'ai',
      ...(p.aiDifficulty != null && { aiDifficulty: p.aiDifficulty }),
      ...(p.aiType != null && { aiType: p.aiType }),
    })),
    ...(state.winner !== undefined && { winner: state.winner }),
    outcome: reason,
    finalScore,
    startedAt,
    endedAt,
    totalMoves: detail.totalMoves,
    totalDurationMs: detail.durationMs ?? elapsed,
    moves: state.moveHistory.map(moveToMoveRecord),
    metadata: {
      recordVersion: '1.0.0',
      createdAt: endedAt.toISOString(),
      source: 'self_play',
      sourceId: detail.gameId,
      eligibleForTraining: false,
      tags: ['self_play'],
    },
  };
  const replay = reconstructStateAtMove(record, record.totalMoves);
  if (
    replay.gameStatus !== 'completed' ||
    replay.currentPhase !== 'game_over' ||
    replay.winner !== state.winner ||
    replay.totalRingsEliminated !== state.totalRingsEliminated ||
    fingerprintGameState(replay) !== fingerprintGameState(state)
  ) {
    throw new Error('Self-play record did not round-trip');
  }
  return record;
}
