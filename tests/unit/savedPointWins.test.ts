import { checkSandboxVictory } from '../../src/client/sandbox/sandboxVictory';
import { BoardManager } from '../../src/server/game/BoardManager';
import { RuleEngine } from '../../src/server/game/RuleEngine';
import {
  checkScoreThreshold,
  evaluateVictory,
} from '../../src/shared/engine/aggregates/VictoryAggregate';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import {
  getValidMoves,
  processTurn,
  toVictoryState,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import { rulesForNewGame, type RulesChoice } from '../../src/shared/engine/standardRules';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import type { BoardType, Move } from '../../src/shared/types/game';
import { addMarker, addStack, createTestPlayer } from '../utils/fixtures';

const boards: [BoardType, RulesChoice, number, Move['leaves']][] = [
  ['square8', { level: 'simple' }, 36, undefined],
  ['hex8', { level: 'simple' }, 60, undefined],
  ['square8', {}, 60, undefined],
  ['square8', { level: 'expert' }, 72, undefined],
  ['hex8', {}, 96, undefined],
  ['square8', { edges: 'sides', leaveRing: false }, 40, undefined],
  ['square8', { edges: 'corners' }, 60, undefined],
  ['square8', { level: 'expert' }, 72, 'top'],
  ['square8', { level: 'expert' }, 72, 'bottom'],
];

function lastChoice(board: BoardType, choice: RulesChoice, players = 2) {
  const state = createInitialGameState(
    'scores',
    board,
    Array.from({ length: players }, (_, i) => createTestPlayer(i + 1)),
    { type: 'rapid', initialTime: 600, increment: 0 },
    false,
    1,
    rulesForNewGame(board, players, choice)
  );
  const cell = (x: number, y: number) => (board === 'hex8' ? { x, y, z: -x - y } : { x, y });
  addStack(state.board, cell(0, 0), 1, 2);
  addMarker(state.board, cell(choice.edges ? 6 : 2, 0), 1);
  addStack(state.board, choice.edges ? cell(2, 1) : cell(1, 3), 1);
  addStack(state.board, choice.edges ? cell(1, 2) : cell(0, 3), 2);
  state.players[0].ringsInHand -= 3;
  state.players[1].ringsInHand--;
  state.gameStatus = 'active';
  state.currentPhase = 'movement';
  return state;
}

const closeTurn: Move = {
  id: 'end',
  type: 'no_territory_action',
  player: 1,
  to: { x: 0, y: 0 },
  timestamp: new Date(0),
  moveNumber: 1,
  thinkTime: 0,
};

it.each(boards)(
  'keeps the %s %j result at %i points through save and review (leaving %s)',
  (boardType, choice, target, leaves) => {
    const state = lastChoice(boardType, choice);
    // Leaving the opponent's bottom ring gives them the stack at the origin.
    if (leaves === 'bottom') {
      const stack = state.board.stacks.get('0,0');
      if (!stack) throw new Error('Expected the starting stack');
      stack.rings = [1, 2];
      stack.capHeight = 1;
      state.players[0].ringsInHand++;
      state.players[1].ringsInHand--;
    }
    const earned = leaves === 'bottom' ? 1 : 2;
    state.turnPoints = { points: [target - earned, 3], ringsAtTurnStart: 0 };
    const move = getValidMoves(state).find(
      (m) =>
        m.type === 'move_stack' &&
        m.from?.x === 0 &&
        m.from.y === 0 &&
        m.to?.x === (choice.edges ? 6 : 2) &&
        m.to.y === 0 &&
        (!choice.edges || m.direction?.x === -1) &&
        m.leaves === leaves
    );
    if (!move) throw new Error('Expected a legal move onto the marker');
    let result = processTurn(state, move);
    const moves = [move];
    for (const type of ['no_line_action', 'no_territory_action'] as const) {
      if (result.nextState.gameStatus !== 'active') break;
      const pending = { ...result.nextState, moveHistory: [...moves] };
      // One ring knocked out. The points are still pending.
      expect(checkScoreThreshold(pending)).toBeNull();
      expect(evaluateVictory(pending).isGameOver).toBe(false);
      const action = { ...closeTurn, type, id: type, moveNumber: moves.length + 1 };
      result = processTurn(pending, action);
      moves.push(action);
    }
    const { nextState, victoryResult } = result;
    const expected = { winner: 1, reason: 'ring_elimination' };
    expect(victoryResult).toMatchObject(expected);
    expect(nextState.turnPoints?.points).toEqual([target, 3]);
    const replay = new CanonicalReplayEngine({
      gameId: state.id,
      boardType,
      numPlayers: 2,
      initialState: serializeGameState({ ...nextState, moveHistory: moves }),
    });
    expect(replay.isGameOver()).toBe(true);
    expect(replay.getVictoryResult()).toMatchObject(expected);
    const saved = replay.getState();
    expect(checkScoreThreshold(saved)).toMatchObject(expected);
    expect(toVictoryState(saved)).toMatchObject(expected);
    expect(checkSandboxVictory(saved)).toMatchObject(expected);
    expect(
      new RuleEngine(new BoardManager(boardType), boardType).checkGameEnd(saved)
    ).toMatchObject(expected);
  }
);

it('keeps territory ahead of points when both targets are met', () => {
  const state = lastChoice('square8', {});
  state.turnPoints = { points: [72, 0], ringsAtTurnStart: 1 };
  for (let n = 26; n < 59; n++) state.board.collapsedSpaces.set(`${n % 8},${Math.floor(n / 8)}`, 1);
  expect(evaluateVictory(state)).toMatchObject({ winner: 1, reason: 'territory_control' });
});

it('uses the stored seat order and permits overshooting the target', () => {
  const state = lastChoice('square8', {});
  state.players.reverse();
  state.turnPoints = { points: [73, 7], ringsAtTurnStart: 1 };
  expect(evaluateVictory(state)).toMatchObject({ winner: 2, reason: 'ring_elimination' });
});

it('requires a complete scoreboard and respects the original multiplier target', () => {
  const state = lastChoice('square8', {});
  state.rulesOptions = { scoring: 'multiplier' };
  expect(checkScoreThreshold(state)).toBeNull();
  for (const points of [[36], [3, 7, 36], [35, 7]]) {
    state.turnPoints = { points, ringsAtTurnStart: 1 };
    expect(checkScoreThreshold(state)).toBeNull();
  }
  state.turnPoints = { points: [36, 7], ringsAtTurnStart: 1 };
  expect(checkScoreThreshold(state)).toMatchObject({ winner: 1, reason: 'ring_elimination' });
});

it('does not credit stale points to a departed player or a classic game', () => {
  const state = lastChoice('square8', {}, 3);
  state.turnPoints = { points: [99, 0, 0], ringsAtTurnStart: 1 };
  state.moveHistory = [{ ...closeTurn, type: 'resign' }];
  expect(evaluateVictory(state).isGameOver).toBe(false);
  const classic = lastChoice('square8', { classic: true });
  classic.turnPoints = { points: [99, 0], ringsAtTurnStart: 1 };
  expect(checkScoreThreshold(classic)).toBeNull();
  classic.players[0].eliminatedRings = classic.victoryThreshold;
  expect(evaluateVictory(classic)).toMatchObject({ winner: 1, reason: 'ring_elimination' });
});
