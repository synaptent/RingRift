import type { SelfPlayGameDetail } from '../../src/server/services/SelfPlayGameService';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { reconstructStateAtMove } from '../../src/shared/engine/replayHelpers';
import { games, toRecord } from './differentialRecords';

export function selfPlayFixture(players = 2) {
  const fixture = games.find((g) => g.board === 'hex8' && g.players === players)!;
  const record = toRecord(fixture);
  const initial = reconstructStateAtMove(record, 0);
  const final = reconstructStateAtMove(record, record.totalMoves);
  const detail: SelfPlayGameDetail = {
    gameId: 'sp-1',
    boardType: fixture.board,
    numPlayers: players,
    winner: record.winner!,
    totalMoves: record.totalMoves,
    totalTurns: fixture.moves.filter((m) => m.phase === 'ring_placement').length,
    createdAt: '2024-01-01T00:00:00Z',
    completedAt: '2024-01-01T00:05:00Z',
    source: 'self_play_pipeline',
    terminationReason: record.outcome,
    durationMs: 300_000,
    initialState: serializeGameState({ ...initial, gameStatus: 'active' }),
    moves: fixture.moves.map((move, i) => ({
      moveNumber: i,
      turnNumber: i,
      player: Number(move.player),
      phase: String(move.phase),
      moveType: String(move.type),
      move,
      thinkTimeMs: 0,
      engineEval: null,
    })),
    players: final.players.map((p) => ({
      playerNumber: p.playerNumber,
      playerType: 'ai',
      aiType: 'heuristic',
      aiDifficulty: 5,
      aiProfileId: null,
      finalEliminatedRings: p.eliminatedRings,
      finalTerritorySpaces: p.territorySpaces,
    })),
  };
  return { detail, final };
}
