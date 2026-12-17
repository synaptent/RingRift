import type { GameState, Move } from '../../src/shared/types/game';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import {
  serializeGameState,
  deserializeGameState,
} from '../../src/shared/engine/contracts/serialization';
import { hashGameState } from '../../src/shared/engine/core';
import { processTurn, getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import {
  evaluateVictory,
  checkScoreThreshold,
} from '../../src/shared/engine/aggregates/VictoryAggregate';
import { replayMetadata } from '../../src/server/services/replayMetadata';

const config = {
  gameId: 'seats',
  boardType: 'square8' as const,
  numPlayers: 3,
  strictReplay: true,
};
const rules = { turnProtocol: 'explicit-v2', departureProtocol: 'r185-v1' } as const;
function fresh(): GameState {
  const state = new CanonicalReplayEngine(config).getState();
  return { ...state, rulesOptions: rules };
}
function exit(player: number, n = 1, type: 'resign' | 'timeout' = 'resign'): Move {
  return {
    id: String(n),
    player,
    moveNumber: n,
    type,
    to: { x: 0, y: 0 },
    thinkTime: 0,
    timestamp: new Date(0),
  };
}

it('serializes an effective departure once, keeps owners and rejects mismatched checkpoints', async () => {
  const initialState = fresh();
  const original = initialState.players.map((p) => p.id);
  const first = new CanonicalReplayEngine({ ...config, initialState });
  const result = await first.applyMove(exit(2));
  expect(result.success).toBe(true);
  const pending = first.getState();
  expect(pending.moveHistory.map((m) => m.player)).toEqual([2]);
  expect(pending.players[1].ringsInHand).toBe(0);
  expect(pending.currentPlayer).toBe(1);
  expect(initialState.players[1].ringsInHand).toBe(18);
  expect(getValidMoves(pending).some((m) => ['timeout', 'resign'].includes(m.type))).toBe(false);
  const save = serializeGameState(pending);
  expect(replayMetadata({ status: 'active', gameState: save }).rulesOptions).toEqual(rules);
  expect(deserializeGameState(save).players.map((p) => p.id)).toEqual(original);
  expect(() => new CanonicalReplayEngine({ ...config, initialState: pending })).toThrow(
    'resumeSnapshot'
  );
  for (const patch of [
    { gameId: 'other' },
    { strictReplay: false },
    { numPlayers: 2 },
    { initialState },
  ]) {
    expect(() => new CanonicalReplayEngine({ ...config, ...patch, resumeSnapshot: save })).toThrow(
      'checkpoint'
    );
  }
  const reader = new CanonicalReplayEngine({ ...config, resumeSnapshot: save });
  expect(reader.getMoveCount()).toBe(1);
  expect(hashGameState(reader.getState())).toEqual(hashGameState(pending));
  expect((await reader.applyMove(exit(2, 2))).success).toBe(false);
  expect(reader.getMoveCount()).toBe(1);
  const after = await reader.applyMove(exit(1, 2, 'timeout'));
  expect(after.success).toBe(true);
  expect(after.victoryResult).toMatchObject({ winner: 3, reason: 'timeout' });
  expect(after.state).toMatchObject({ currentPlayer: 3, winner: 3, currentPhase: 'game_over' });
  expect((await reader.applyMove(exit(3, 3))).success).toBe(false);
});

it('keeps original thresholds and claimed land but excludes the leaver at every victory gate', () => {
  const state = fresh();
  const move = exit(2);
  const played = processTurn(state, move).nextState;
  const after = { ...played, moveHistory: [move] };
  expect(after.victoryThreshold).toBe(24);
  after.players[1].eliminatedRings = 24;
  expect(evaluateVictory(after).isGameOver).toBe(false);
  expect(checkScoreThreshold(after)).toBeNull();
  for (let i = 0; i < 44; i++)
    after.board.collapsedSpaces.set((i % 8) + ',' + Math.floor(i / 8), i < 22 ? 2 : 3);
  expect(evaluateVictory(after).isGameOver).toBe(false);
  expect(checkScoreThreshold(after)).toBeNull();
  after.board.collapsedSpaces.set('4,5', 3);
  expect(evaluateVictory(after).winner).toBe(3);
  expect(checkScoreThreshold(after)?.winner).toBe(3);
});

it('cannot interrupt a turn or remove a seat under an unversioned protocol', () => {
  const state = fresh();
  const placement = getValidMoves(state).find((m) => m.type === 'place_ring');
  if (!placement) throw new Error('no placement');
  const mid = processTurn(state, placement).nextState;
  mid.moveHistory = [placement];
  expect(() => processTurn(mid, exit(3, 2))).toThrow('boundary');
  expect(() =>
    processTurn({ ...state, rulesOptions: { departureProtocol: 'r185-v1' } }, exit(3))
  ).toThrow('departure');
  expect(() => processTurn(state, exit(4))).toThrow('departure');
  expect(() => processTurn(state, exit(2, 3))).toThrow('departure');
  expect(processTurn(mid, exit(1, 2)).nextState).toMatchObject({
    currentPhase: 'ring_placement',
    currentPlayer: 2,
  });
});
