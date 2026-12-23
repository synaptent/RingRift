import { BoardManager } from '../../src/server/game/BoardManager';
import { RuleEngine } from '../../src/server/game/RuleEngine';
import { getValidMoves as getOrchestratorValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import type { BoardType, GameState, Move } from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import { createTestBoard, createTestGameState, pos, addMarker, addStack } from '../utils/fixtures';

function createRecoveryEligibleState(boardType: BoardType = 'square8'): GameState {
  const board = createTestBoard(boardType);
  // Player 1 has no controlled stacks, no rings in hand, at least one marker,
  // and a buried ring beneath Player 2's stack at (6, 6).
  board.stacks.set(positionToString(pos(6, 6)), {
    position: pos(6, 6),
    rings: [2, 1], // top=P2, bottom=P1 (buried ring for P1)
    stackHeight: 2,
    capHeight: 1,
    controllingPlayer: 2,
  });

  const state = createTestGameState({
    boardType,
    board,
    currentPlayer: 1,
    currentPhase: 'movement',
  });
  state.players[0].ringsInHand = 0;
  return state;
}

describe('RuleEngine movement, recovery, and bookkeeping parity with canonical turnOrchestrator', () => {
  const boardType: BoardType = 'square8';

  it('filters movement-phase getValidMoves by mustMoveFromStackKey to match canonical turnOrchestrator', () => {
    const board = createTestBoard(boardType);
    addStack(board, pos(1, 1), 1, 1);
    addStack(board, pos(5, 5), 1, 1);
    // Add an opponent stack adjacent to (5,5) so captures from the non-placed stack exist too
    addStack(board, pos(5, 6), 2, 1);

    const state = createTestGameState({
      boardType,
      board,
      currentPlayer: 1,
      currentPhase: 'movement',
      mustMoveFromStackKey: '1,1',
    });

    const engine = new RuleEngine(new BoardManager(boardType), boardType);
    const ruleMoves = engine.getValidMoves(state);
    const canonicalMoves = getOrchestratorValidMoves(state);

    expect(ruleMoves.length).toBeGreaterThan(0);
    expect(ruleMoves.every((m) => m.from && positionToString(m.from) === '1,1')).toBe(true);
    expect(
      ruleMoves
        .map((m) => `${m.type}:${positionToString(m.from!)}->${positionToString(m.to!)}`)
        .sort()
    ).toEqual(
      canonicalMoves
        .map((m) => `${m.type}:${positionToString(m.from!)}->${positionToString(m.to!)}`)
        .sort()
    );
  });

  it('validateMove rejects move_stack and overtaking_capture from a stack other than mustMoveFromStackKey', () => {
    const board = createTestBoard(boardType);
    addStack(board, pos(1, 1), 1, 1);
    addStack(board, pos(5, 5), 1, 2);
    addStack(board, pos(5, 6), 2, 1);

    const state = createTestGameState({
      boardType,
      board,
      currentPlayer: 1,
      currentPhase: 'movement',
      mustMoveFromStackKey: '1,1',
    });

    const engine = new RuleEngine(new BoardManager(boardType), boardType);

    const wrongStackMove: Move = {
      id: 'wrong-stack-move',
      type: 'move_stack',
      player: 1,
      from: pos(5, 5),
      to: pos(3, 5),
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 2,
    };
    const rightStackMove: Move = {
      id: 'right-stack-move',
      type: 'move_stack',
      player: 1,
      from: pos(1, 1),
      to: pos(1, 2),
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 2,
    };
    const wrongStackCapture: Move = {
      id: 'wrong-stack-capture',
      type: 'overtaking_capture',
      player: 1,
      from: pos(5, 5),
      captureTarget: pos(5, 6),
      to: pos(5, 7),
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 2,
    };

    expect(engine.validateMove(wrongStackMove, state)).toBe(false);
    expect(engine.validateMove(wrongStackCapture, state)).toBe(false);
    expect(engine.validateMove(rightStackMove, state)).toBe(true);
  });

  it('validateMove accepts canonical bookkeeping and skip_capture moves that pass FSM validation', () => {
    const board = createTestBoard(boardType);
    addStack(board, pos(2, 2), 1, 2);
    addStack(board, pos(3, 2), 2, 1);

    const engine = new RuleEngine(new BoardManager(boardType), boardType);

    // 1. no_placement_action emitted by RuleEngine.getValidMoves when ringsInHand === 0
    const placementState = createTestGameState({
      boardType,
      board,
      currentPlayer: 1,
      currentPhase: 'ring_placement',
    });
    placementState.players[0].ringsInHand = 0;
    const placementMoves = engine.getValidMoves(placementState);
    expect(placementMoves).toHaveLength(1);
    expect(placementMoves[0].type).toBe('no_placement_action');
    expect(engine.validateMove(placementMoves[0], placementState)).toBe(true);

    // 2. no_movement_action emitted by RuleEngine.getValidMoves when player has no stacks or recovery
    const emptyBoard = createTestBoard(boardType);
    const noMoveState = createTestGameState({
      boardType,
      board: emptyBoard,
      currentPlayer: 1,
      currentPhase: 'movement',
    });
    const noMoveList = engine.getValidMoves(noMoveState);
    expect(noMoveList).toHaveLength(1);
    expect(noMoveList[0].type).toBe('no_movement_action');
    expect(engine.validateMove(noMoveList[0], noMoveState)).toBe(true);

    // 3. skip_capture in capture phase (optional post-movement capture per RR-CANON-R073)
    const captureState = createTestGameState({
      boardType,
      board,
      currentPlayer: 1,
      currentPhase: 'capture',
    });
    const skipCaptureMove: Move = {
      id: 'skip-capture-1',
      type: 'skip_capture',
      player: 1,
      to: pos(0, 0),
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };
    expect(engine.validateMove(skipCaptureMove, captureState)).toBe(true);
  });

  it('rejects skip_recovery when mustMoveFromStackKey is set (matching enumerateRecoveryMoves)', () => {
    const state = createRecoveryEligibleState(boardType);
    addMarker(state.board, pos(2, 2), 1);
    state.mustMoveFromStackKey = '1,1';

    const engine = new RuleEngine(new BoardManager(boardType), boardType);
    const skipRecovery: Move = {
      id: 'skip-recovery-1',
      type: 'skip_recovery',
      player: 1,
      to: pos(0, 0),
      timestamp: new Date(),
      thinkTime: 0,
      moveNumber: 1,
    };
    expect(engine.validateMove(skipRecovery, state)).toBe(false);
  });

  it('enumerates fallback recovery slides and skip_recovery identically to turnOrchestrator', () => {
    const state = createRecoveryEligibleState(boardType);
    addMarker(state.board, pos(2, 2), 1);

    const engine = new RuleEngine(new BoardManager(boardType), boardType);
    const ruleMoves = engine.getValidMoves(state);
    const canonicalMoves = getOrchestratorValidMoves(state);

    expect(ruleMoves.some((m) => m.type === 'skip_recovery')).toBe(true);
    expect(
      ruleMoves.some((m) => m.type === 'recovery_slide' && m.recoveryMode === 'fallback')
    ).toBe(true);
    expect(ruleMoves.map((m) => m.type).sort()).toEqual(canonicalMoves.map((m) => m.type).sort());
  });
});
