/**
 * RR-CANON-R200/R202/R205: once a player has moved and declined the optional
 * capture, the "only the placed stack may move" limit is over. skip_capture
 * used to carry it into line_processing. When the line payment then removed
 * that stack, forced elimination looked available to a player who had already
 * moved and still had a mobile stack, so TypeScript reported ANM=false where
 * Python (and TypeScript without the skipped capture) reported ANM=true.
 * Found by the replay parity check, square8 two players, seed 144142022.
 */
import {
  computeGlobalLegalActionsSummary,
  hasAnyGlobalMovementOrCapture,
  isANMState,
} from '../../src/shared/engine/globalActions';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { GameState, Move } from '../../src/shared/types/game';
import {
  addMarker,
  addStack,
  createTestBoard,
  createTestGameState,
  createTestPlayer,
  pos,
} from '../utils/fixtures';

/**
 * Player 1 has placed a ring and moved it from 0,2 to 2,2, where it could
 * capture 4,2. The move completed a four-marker line on row 0. Player 1's
 * other stack at 6,6 is free to move.
 */
function afterLanding(): GameState {
  const board = createTestBoard('square8');
  addStack(board, pos(2, 2), 1, 1);
  addStack(board, pos(4, 2), 2, 1);
  addStack(board, pos(6, 6), 1, 1);
  for (const x of [0, 1, 2, 3]) addMarker(board, pos(x, 0), 1);
  const landing = {
    id: 'landing',
    type: 'move_stack',
    player: 1,
    from: pos(0, 2),
    to: pos(2, 2),
    timestamp: new Date(0),
    thinkTime: 0,
    moveNumber: 1,
  } as Move;
  return createTestGameState({
    board,
    currentPlayer: 1,
    currentPhase: 'capture',
    gameStatus: 'active',
    moveHistory: [landing],
    mustMoveFromStackKey: '2,2',
    players: [createTestPlayer(1, { ringsInHand: 0 }), createTestPlayer(2, { ringsInHand: 5 })],
  });
}

function play(state: GameState, matches: (m: Move) => boolean): GameState {
  const move = getValidMoves(state).find(matches);
  if (!move) throw new Error(`move not offered in ${state.currentPhase}`);
  const { nextState } = processTurn(state, move);
  return { ...nextState, moveHistory: [...state.moveHistory, move] };
}

describe('skip_capture ends the must-move limit', () => {
  it('clears it on entry to line_processing', () => {
    const state = play(afterLanding(), (m) => m.type === 'skip_capture');
    expect(state.currentPhase).toBe('line_processing');
    expect(state.mustMoveFromStackKey).toBeUndefined();
  });

  it('does not offer forced elimination after the line payment removes the moved stack', () => {
    let state = play(afterLanding(), (m) => m.type === 'skip_capture');
    state = play(state, (m) => m.type === 'process_line');
    state = play(
      state,
      (m) => m.type === 'eliminate_rings_from_stack' && m.to?.x === 2 && m.to?.y === 2
    );

    expect(state.gameStatus).toBe('active');
    expect(state.currentPhase).toBe('line_processing');
    expect(state.currentPlayer).toBe(1);
    expect(state.board.stacks.has('2,2')).toBe(false);
    expect(hasAnyGlobalMovementOrCapture(state, 1)).toBe(true);
    expect(computeGlobalLegalActionsSummary(state, 1)).toEqual({
      hasTurnMaterial: true,
      hasGlobalPlacementAction: false,
      hasPhaseLocalInteractiveMove: false,
      hasForcedEliminationAction: false,
    });
    expect(isANMState(state)).toBe(true);
  });
});
