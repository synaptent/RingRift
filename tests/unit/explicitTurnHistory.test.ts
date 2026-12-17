import { replayMetadata } from '../../src/server/services/replayMetadata';
import fixture from '../fixtures/hosted-recovery-712.json';
import { games, toRecord } from '../utils/differentialRecords';
import { reconstructStateAtMove } from '../../src/shared/engine/replayHelpers';
import {
  serializeGameState,
  deserializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { hashGameState } from '../../src/shared/engine/core';
import { processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { GameRecord } from '../../src/shared/types/gameRecord';
import type { Move } from '../../src/shared/types/game';

const archived = fixture as unknown as GameRecord;
function explicit(record: GameRecord): GameRecord {
  return { ...record, rulesOptions: { ...record.rulesOptions, turnProtocol: 'explicit-v2' } };
}

it('R172 declares the win after the last required action, before a fourth round', () => {
  const updated = explicit(archived);
  expect(reconstructStateAtMove(archived, 147).gameStatus).toBe('active');
  expect(reconstructStateAtMove(archived, 164).winner).toBe(1);
  const state = reconstructStateAtMove(updated, 146);
  expect(state.currentPhase).toBe('territory_processing');
  expect(state.gameStatus).toBe('active');
  const restored = deserializeGameState(serializeGameState(state));
  expect(restored.turnEvidence).toEqual(state.turnEvidence);
  expect(hashGameState(restored)).toBe(hashGameState(state));
  const last = { ...updated.moves[146], id: '147', timestamp: new Date(0), thinkTime: 0 } as Move;
  const result = processTurn(restored, last);
  expect(result.victoryResult).toMatchObject({ winner: 1, reason: 'last_player_standing' });
  expect(result.victoryResult?.gameEndExplanation).toBeDefined();
  expect(reconstructStateAtMove(updated, 147)).toMatchObject({
    gameStatus: 'completed',
    winner: 1,
    currentPhase: 'game_over',
  });
  expect(() => reconstructStateAtMove(updated, 148)).toThrow(/148/);
});

it('R075 requires an explicit empty territory phase before the cap is removed', () => {
  const game = games.find((g) => g.board === 'square8' && g.seed === 2000);
  if (!game) throw new Error('missing blocked fixture');
  const old = toRecord(game),
    updated = explicit(old);
  const legacy = reconstructStateAtMove(old, 106),
    state = reconstructStateAtMove(updated, 106);
  expect(legacy.currentPhase).toBe('forced_elimination');
  expect(state.currentPhase).toBe('territory_processing');
  expect(state.totalRingsEliminated).toBe(legacy.totalRingsEliminated);
  expect(() => reconstructStateAtMove(updated, 107)).toThrow(/107/);
  const skip = {
    id: '107',
    type: 'no_territory_action',
    to: { x: 0, y: 0 },
    moveNumber: 107,
    timestamp: new Date(0),
    thinkTime: 0,
    player: state.currentPlayer,
  } as Move;
  const next = processTurn(state, skip).nextState;
  expect(next.currentPhase).toBe('forced_elimination');
  expect(next.currentPlayer).toBe(state.currentPlayer);
  expect(next.totalRingsEliminated).toBe(state.totalRingsEliminated);
  expect(next.board.stacks).toEqual(state.board.stacks);
});

it('preserves the replay protocol but keeps private snapshots out of the replay metadata', () => {
  const state = reconstructStateAtMove(explicit(archived), 12);
  const output = replayMetadata({ status: 'active', gameState: serializeGameState(state) });
  expect(output.rulesOptions?.turnProtocol).toBe('explicit-v2');
  expect(output).not.toHaveProperty('turnEvidence');
  expect(
    replayMetadata({
      status: 'active',
      gameState: serializeGameState(reconstructStateAtMove(archived, 12)),
    }).rulesOptions
  ).not.toHaveProperty('turnProtocol');
});

it('refuses snapshots with missing, inconsistent or unversioned evidence', () => {
  const state = reconstructStateAtMove(explicit(archived), 146);
  const saved = serializeGameState(state);
  const rows = saved.turnEvidence;
  const last = rows?.at(-1);
  if (!rows || !last) throw new Error('Missing test snapshot rows');
  expect(last[4]).toBe(-1);
  const bad = [
    { turnEvidence: [] },
    { turnEvidence: [...rows, ...rows] },
    { turnEvidence: [...rows.slice(0, -1), [last[0], 3, 4, 1, -1, -1]] },
    { turnEvidence: [...rows.slice(0, -1), [3, 3, 3, 1, -1, -1]] },
    { turnEvidence: [...rows.slice(0, -1), [last[0], 3, 3, 1, -1, 0]] },
    { turnEvidence: [...rows.slice(0, -1), [last[0], 3, 3, 2, -1, -1]] },
    { turnEvidence: [last, ...rows.slice(1)] },
    { rulesOptions: {} },
    { lpsRoundsRequired: 0 },
  ];
  for (const fields of bad) {
    expect(() => deserializeGameState({ ...saved, ...fields } as typeof saved)).toThrow(
      /turn evidence|LPS round/
    );
  }
});
