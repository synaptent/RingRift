import {
  replaceMapContents,
  replaceArrayContents,
  replaceObjectContents,
  copyBoardStateInPlace,
} from '../../src/shared/engine/boardMutationHelpers';
import {
  validateChainCaptureContinuation,
  getChainCaptureMoves,
  MinimalChainCaptureState,
} from '../../src/shared/engine/chainCaptureTracking';
import { applyProcessLineDecision } from '../../src/shared/engine/lineDecisionHelpers';
import {
  groupLineDecisionOptions,
  resolveLineOrderResponse,
  buildLineOrderChoice,
  collapsesWholeLine,
} from '../../src/shared/engine/lineDecisionChoices';
import { computeNextMoveNumber } from '../../src/shared/engine/sharedDecisionHelpers';
import type { BoardState, GameState, LineInfo, Move } from '../../src/shared/types/game';

function makeHexState(): GameState {
  const board: BoardState = {
    type: 'hex8',
    size: 9,
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    formedLines: [],
    territories: new Map(),
    eliminatedRings: { 1: 0, 2: 0 },
  };
  return {
    id: 'test-w17',
    boardType: 'hex8',
    board,
    players: [
      {
        id: 'p1',
        username: 'P1',
        type: 'human',
        playerNumber: 1,
        isReady: true,
        timeRemaining: 600000,
        ringsInHand: 10,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
      {
        id: 'p2',
        username: 'P2',
        type: 'human',
        playerNumber: 2,
        isReady: true,
        timeRemaining: 600000,
        ringsInHand: 10,
        eliminatedRings: 0,
        territorySpaces: 0,
      },
    ],
    currentPhase: 'line_processing',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(0),
    lastMoveAt: new Date(0),
    isRated: false,
    maxPlayers: 2,
    totalRingsInPlay: 20,
    totalRingsEliminated: 0,
    victoryThreshold: 18,
    territoryVictoryThreshold: 31,
  } as unknown as GameState;
}

describe('Wave 17 boardMutationHelpers, chainCaptureTracking & decision helpers parity', () => {
  it('boardMutationHelpers: self-copying preserves data instead of wiping Maps/arrays/objects/board', () => {
    const m = new Map([['a', 1]]);
    replaceMapContents(m, m);
    expect(m.get('a')).toBe(1);

    const a = [1, 2, 3];
    replaceArrayContents(a, a);
    expect(a).toEqual([1, 2, 3]);

    const o: Record<string, number> = { 1: 5 };
    replaceObjectContents(o, o);
    expect(o).toEqual({ 1: 5 });

    const board = makeHexState().board;
    board.markers.set('0,0,0', { player: 1, position: { x: 0, y: 0, z: 0 }, type: 'regular' });
    board.eliminatedRings[1] = 3;
    copyBoardStateInPlace(board, board);
    expect(board.markers.size).toBe(1);
    expect(board.eliminatedRings[1]).toBe(3);

    // Also copies board.type when copying from a different board
    const target: BoardState = {
      ...makeHexState().board,
      type: 'square8',
      size: 8,
    };
    copyBoardStateInPlace(target, board);
    expect(target.type).toBe('hex8');
    expect(target.size).toBe(9);
  });

  it('chainCaptureTracking: rejects inactive MinimalChainCaptureState and accepts 2D/3D equivalent hex positions', () => {
    const inactive: MinimalChainCaptureState = {
      playerNumber: 1,
      currentPosition: { x: 1, y: 0, z: -1 },
      isActive: false,
    };
    const contMove = {
      id: 'c1',
      type: 'continue_capture_segment',
      player: 1,
      from: { x: 1, y: 0 },
      to: { x: 3, y: 0 },
      captureTarget: { x: 2, y: 0 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    // Inactive state must be rejected
    expect(validateChainCaptureContinuation(contMove, inactive)).toBe(false);

    // Active state with 3D hex currentPosition must match 2D hex move.from for the same cell
    const active: MinimalChainCaptureState = { ...inactive, isActive: true };
    expect(validateChainCaptureContinuation(contMove, active)).toBe(true);
  });

  it('chainCaptureTracking: getChainCaptureMoves returns empty array for inactive MinimalChainCaptureState', () => {
    const state = makeHexState();
    state.board.stacks.set('0,0,0', {
      position: { x: 0, y: 0, z: 0 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    state.board.stacks.set('1,0,-1', {
      position: { x: 1, y: 0, z: -1 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });

    const inactive: MinimalChainCaptureState = {
      playerNumber: 1,
      currentPosition: { x: 0, y: 0, z: 0 },
      isActive: false,
    };

    expect(getChainCaptureMoves(state, inactive)).toEqual([]);
  });

  it('lineDecisionHelpers: resolves 2D hex move.formedLines[0] against 3D board lines without collapsing the wrong line', () => {
    const state = makeHexState();
    const lineA: LineInfo = {
      player: 1,
      length: 4,
      direction: { x: 1, y: 0, z: -1 },
      positions: [
        { x: -1, y: -1, z: 2 },
        { x: 0, y: -1, z: 1 },
        { x: 1, y: -1, z: 0 },
        { x: 2, y: -1, z: -1 },
      ],
    };
    const lineB: LineInfo = {
      player: 1,
      length: 4,
      direction: { x: 1, y: 0, z: -1 },
      positions: [
        { x: -1, y: 1, z: 0 },
        { x: 0, y: 1, z: -1 },
        { x: 1, y: 1, z: -2 },
        { x: 2, y: 1, z: -3 },
      ],
    };
    state.board.formedLines = [lineA, lineB];
    for (const p of [...lineA.positions, ...lineB.positions]) {
      state.board.markers.set(`${p.x},${p.y},${p.z}`, { player: 1, position: p, type: 'regular' });
    }

    // Move targets lineB using 2D hex coordinates (z omitted)
    const moveTargetingB = {
      id: 'p-b',
      type: 'process_line',
      player: 1,
      to: { x: -1, y: 1 },
      formedLines: [
        {
          player: 1,
          length: 4,
          direction: { x: 1, y: 0, z: -1 },
          positions: lineB.positions.map(({ x, y }) => ({ x, y })),
        },
      ],
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    const { nextState } = applyProcessLineDecision(state, moveTargetingB);
    // Line B must be collapsed and Line A must remain intact!
    expect(nextState.board.collapsedSpaces.has('-1,1,0')).toBe(true);
    expect(nextState.board.collapsedSpaces.has('-1,-1,2')).toBe(false);
    expect(nextState.board.markers.has('-1,-1,2')).toBe(true);
  });

  it('lineDecisionHelpers: invalidates intersecting 2D/3D hex formedLines and avoids double-counting already-collapsed spaces', () => {
    const state = makeHexState();
    const line3D: LineInfo = {
      player: 1,
      length: 4,
      direction: { x: 1, y: 0, z: -1 },
      positions: [
        { x: 0, y: 0, z: 0 },
        { x: 1, y: 0, z: -1 },
        { x: 2, y: 0, z: -2 },
        { x: 3, y: 0, z: -3 },
      ],
    };
    // Intersecting cached line stored with 2D hex coordinates sharing (1,0)
    const intersecting2D: LineInfo = {
      player: 1,
      length: 4,
      direction: { x: 0, y: -1, z: 1 },
      positions: [
        { x: 1, y: 1 },
        { x: 1, y: 0 },
        { x: 1, y: -1 },
        { x: 1, y: -2 },
      ],
    };
    state.board.formedLines = [line3D, intersecting2D];
    // One position (0,0,0) was already collapsed
    state.board.collapsedSpaces.set('0,0,0', 1);

    const move = {
      id: 'p-1',
      type: 'process_line',
      player: 1,
      to: { x: 0, y: 0, z: 0 },
      formedLines: [line3D],
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    } as unknown as Move;

    const { nextState } = applyProcessLineDecision(state, move);
    // Only 3 newly collapsed cells (1,0,-1), (2,0,-2), (3,0,-3)
    expect(nextState.players[0].territorySpaces).toBe(3);
    // Intersecting 2D line must be invalidated and removed from formedLines
    expect(nextState.board.formedLines).toHaveLength(0);
  });

  it('lineDecisionChoices: groups equivalent 2D/3D hex line moves together, supports lineId response, and handles collapsed >= length', () => {
    const positions3D = [
      { x: 0, y: 0, z: 0 },
      { x: 1, y: 0, z: -1 },
      { x: 2, y: 0, z: -2 },
      { x: 3, y: 0, z: -3 },
      { x: 4, y: 0, z: -4 },
    ];
    const positions2D = positions3D.map(({ x, y }) => ({ x, y }));

    const mAll = {
      id: 'all',
      type: 'choose_line_option',
      player: 1,
      to: positions3D[0],
      formedLines: [
        { player: 1, length: 5, positions: positions3D, direction: { x: 1, y: 0, z: -1 } },
      ],
      collapsedMarkers: positions3D,
    } as unknown as Move;
    const mSeg = {
      id: 'seg',
      type: 'choose_line_option',
      player: 1,
      to: positions2D[0],
      formedLines: [
        { player: 1, length: 5, positions: positions2D, direction: { x: 1, y: 0, z: -1 } },
      ],
      collapsedMarkers: positions2D.slice(0, 4),
    } as unknown as Move;

    const groups = groupLineDecisionOptions([mAll, mSeg]);
    expect(groups).toHaveLength(1);
    expect(groups[0].moves.map((m) => m.id)).toEqual(['all', 'seg']);

    // Resolving by lineId emitted by buildLineOrderChoice
    const otherMove = {
      id: 'other',
      type: 'process_line',
      player: 1,
      to: { x: 0, y: 2 },
      formedLines: [
        {
          player: 1,
          length: 4,
          positions: [
            { x: 0, y: 2 },
            { x: 1, y: 2 },
            { x: 2, y: 2 },
            { x: 3, y: 2 },
          ],
          direction: { x: 1, y: 0 },
        },
      ],
    } as unknown as Move;
    const twoGroups = groupLineDecisionOptions([mAll, otherMove]);
    const choice = buildLineOrderChoice(twoGroups, { id: 'c1', gameId: 'g', playerNumber: 1 });
    const resolved = resolveLineOrderResponse(twoGroups, {
      choiceId: choice.id,
      playerNumber: 1,
      selectedOption: { lineId: 'line-1' },
    } as Parameters<typeof resolveLineOrderResponse>[1]);
    expect(resolved.moves[0].id).toBe('other');

    // Over-specified collapsedMarkers (> lineLength) collapses whole line
    const mOver = {
      ...mAll,
      collapsedMarkers: [...positions3D, { x: 5, y: 0, z: -5 }],
    } as unknown as Move;
    expect(collapsesWholeLine(mOver)).toBe(true);
  });

  it('sharedDecisionHelpers: ignores non-finite moveNumber (Infinity) and falls back cleanly', () => {
    const state = {
      history: [{ moveNumber: Infinity }],
      moveHistory: [{ moveNumber: 7 }],
    } as unknown as GameState;

    expect(computeNextMoveNumber(state)).toBe(8);
  });
});
