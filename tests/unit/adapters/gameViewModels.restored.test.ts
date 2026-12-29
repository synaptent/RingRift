import {
  toEventLogViewModel,
  toHUDViewModel,
  toVictoryViewModel,
} from '../../../src/client/adapters/gameViewModels';
import type { GameHistoryEntry, GameState, Move } from '../../../src/shared/types/game';
import { createTestGameState, createTestMove } from '../../utils/fixtures';

function view(state: GameState) {
  return toHUDViewModel(state, {
    connectionStatus: 'connected',
    lastHeartbeatAt: null,
    isSpectator: true,
  });
}

const placement = createTestMove(1) as Move;
const swap = createTestMove(2, { type: 'swap_sides', moveNumber: 2 }) as Move;

it('does not count a missing row as a change of turn or lose the result', () => {
  const state = createTestGameState({ currentPlayer: 2 });
  Object.assign(state, { moveHistory: [placement, null, createTestMove(1, { moveNumber: 3 })] });
  expect(view(state)).toMatchObject({ turnNumber: 2, moveNumber: 3 });
  state.gameStatus = 'completed';
  state.currentPhase = 'game_over';
  const result = {
    reason: 'resignation' as const,
    winner: 1,
    finalScore: {
      ringsEliminated: { 1: 1, 2: 0 },
      ringsRemaining: { 1: 0, 2: 0 },
      territorySpaces: { 1: 0, 2: 0 },
    },
  };
  const victory = toVictoryViewModel(result, state.players, state);
  expect(victory?.gameSummary.totalTurns).toBe(1);
  expect(victory?.finalStats.find((row) => row.player.playerNumber === 1)?.totalMoves).toBe(2);
});

it('keeps the gap visible in the event log without losing adjacent moves or notices', () => {
  const entries = [
    { moveNumber: 1, actor: 1, action: placement },
    { moveNumber: 2, actor: 2 },
    null,
    { moveNumber: 4, actor: 2, action: createTestMove(2, { moveNumber: 4 }) },
  ];
  const state = createTestGameState({ currentPlayer: 2 });
  Object.assign(state, { history: entries });
  expect(view(state)).toMatchObject({ turnNumber: 2, moveNumber: 4 });
  const log = toEventLogViewModel(state.history, ['Reconnected'], null);
  expect(log.entries.map((e) => e.key)).toEqual(['move-4', 'move-2', 'move-1', 'system-0']);
  expect(log.entries[1].text).toMatch(/#2.*unavailable/i);
  expect(log.entries[0].text).toContain('P2');
  expect(log.entries[2].text).toContain('P1');
});

it('does not announce an incomplete colour swap in the optional log', () => {
  const state = createTestGameState({ currentPlayer: 2 });
  Object.assign(state, { history: [{ moveNumber: 2, actor: 2, action: { type: 'swap_sides' } }] });
  expect(view(state).pieRuleSummary).toBeUndefined();
});

it('recognizes the colour swap after reload even without the structured log', () => {
  const state = createTestGameState({ currentPlayer: 2, moveHistory: [placement, swap] });
  expect(view(state).pieRuleSummary).toBe('P2 swapped colours with P1');
  expect(view(state).turnNumber).toBe(2);
});

it('expires the swap notice after three following actions even on a resumed timeline', () => {
  const entry = { moveNumber: 2, actor: 2, action: swap } as GameHistoryEntry;
  const state = createTestGameState({
    currentPlayer: 2,
    moveHistory: [placement, swap],
    history: [entry],
  });
  for (let moveNumber = 3; moveNumber <= 5; moveNumber++)
    state.moveHistory.push(createTestMove(2, { moveNumber }) as Move);
  expect(view(state).pieRuleSummary).toBe('P2 swapped colours with P1');
  state.moveHistory.push(createTestMove(2, { moveNumber: 6 }) as Move);
  expect(view(state).pieRuleSummary).toBeUndefined();
});
