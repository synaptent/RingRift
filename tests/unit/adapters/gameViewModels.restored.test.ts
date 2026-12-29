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

describe('result before the final snapshot', () => {
  const result = {
    winner: 2,
    reason: 'timeout' as const,
    finalScore: {
      ringsEliminated: { 1: 0, 2: 0 },
      ringsRemaining: { 1: 18, 2: 18 },
      territorySpaces: { 1: 0, 2: 0 },
    },
  };

  it.each([
    ['current player wins', result],
    ['other player wins', { ...result, winner: 1 }],
    ['draw', { reason: 'draw' as const, finalScore: result.finalScore }],
  ] as const)('stops every seat for a spectator (%s)', (_, victoryState) => {
    const state = createTestGameState({ currentPlayer: 2 });
    const hud = toHUDViewModel(state, {
      connectionStatus: 'connected',
      lastHeartbeatAt: null,
      isSpectator: true,
      victoryState,
    });
    for (const player of hud.players) {
      expect(player).toMatchObject({ isCurrentPlayer: false, clockRunning: false });
    }
    // The retained snapshot still describes the live turn.
    expect(view(state).players[1]).toMatchObject({ isCurrentPlayer: true, clockRunning: true });
  });

  it('keeps the winner and final score rows off the active clock', () => {
    const state = createTestGameState({ currentPlayer: 2 });
    const victory = toVictoryViewModel(result, state.players, state);
    expect(victory?.winner).toMatchObject({
      playerNumber: 2,
      isCurrentPlayer: false,
      clockRunning: false,
    });
    if (!victory) throw new Error('Missing result');
    expect(victory.finalStats).toHaveLength(2);
    for (const row of victory.finalStats) {
      expect(row.player).toMatchObject({ isCurrentPlayer: false, clockRunning: false });
    }
  });

  it('retires a pending decision when the result precedes its board', () => {
    const state = createTestGameState({ currentPlayer: 2, currentPhase: 'line_processing' });
    const options = {
      connectionStatus: 'connected' as const,
      lastHeartbeatAt: null,
      isSpectator: false,
      currentUserId: state.players[1]?.id,
      choiceTimeRemainingMs: 3000,
      pendingChoice: {
        id: 'reward',
        type: 'line_reward_option' as const,
        gameId: state.id,
        playerNumber: 2,
        prompt: 'Choose a reward',
        options: [
          'option_1_collapse_all_and_eliminate' as const,
          'option_2_min_collapse_no_elimination' as const,
        ],
      },
    };
    expect(toHUDViewModel(state, options).decisionPhase).toBeDefined();
    expect(
      toHUDViewModel(state, { ...options, victoryState: result }).decisionPhase
    ).toBeUndefined();
  });
});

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
