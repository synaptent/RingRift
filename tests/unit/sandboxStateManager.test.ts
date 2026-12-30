import type { BoardState, GameState } from '../../src/shared/types/game';
import type { LpsTrackingState } from '../../src/shared/engine/lpsTracking';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import {
  cloneBoardState,
  createGameStateSnapshot,
  createInitialPerTurnState,
  getCurrentPlayer,
  getLpsTrackingStateForUI,
  getNextPlayerNumber,
  getSerializedState,
  isAIPlayer,
  isGameActive,
  isHumanPlayer,
  isInteractivePhase,
  resetPerTurnState,
  validateGameStateConsistency,
} from '../../src/client/sandbox/sandboxStateManager';

// The serializer is NOT under test here. The module is replaced by a factory listing only the one
// function sandboxStateManager.ts imports at runtime. States, boards and players below are narrow
// literal casts holding only the fields each helper reads (plus extra fields such as size, type,
// tag, which exist only to see them copied or left out).
jest.mock('../../src/shared/engine/contracts/serialization', () => ({
  serializeGameState: jest.fn(),
}));

// NOTE(owner): importers found with `grep -rn "getNextPlayerNumber\|sandboxStateManager" src`
// (before this file existed): src/client/sandbox/ClientSandboxEngine.ts:108 and
// src/client/sandbox/statePersistence.ts:19, both importing only getSerializedState. No file in
// src imports the getNextPlayerNumber export of sandboxStateManager.ts (no test imported the module
// either). A different function of the same name is at src/client/sandbox/ClientSandboxEngine.ts:2368.

// NOTE(owner): the file header says "GameState getter/setter with defensive cloning"
// (sandboxStateManager.ts:6) and cloneBoardState is documented as "Deep-clone a BoardState for
// defensive copies." (line 69). What the code does (lines 74-84): new Map/array/object containers,
// same stack, marker, territory and line element objects inside them. Pinned below.

// NOTE(owner): getNextPlayerNumber (sandboxStateManager.ts:299-304) with a `current` that is not
// in state.players gets findIndex -1 and returns the first player in the array. Pinned below.

const mSerialize = serializeGameState as jest.Mock;

// GamePhase members: src/shared/types/game.ts:70-84. GameStatus: src/shared/types/game.ts:85.
// PlayerType ('human' | 'ai'): src/shared/types/game.ts:163.
const INTERACTIVE_PHASES = ['ring_placement', 'movement', 'capture', 'chain_capture'] as const;
const NON_INTERACTIVE_PHASES = [
  'line_processing',
  'territory_processing',
  'forced_elimination',
  'game_over',
] as const;
const NON_ACTIVE_STATUSES = ['waiting', 'finished', 'paused', 'abandoned', 'completed'] as const;

// cloneBoardState reads stacks, markers, collapsedSpaces, territories, formedLines and
// eliminatedRings; size, type and extraRef are extra fields that must be copied by reference.
function makeBoard(): BoardState {
  return {
    size: 8,
    type: 'square8',
    extraRef: { tag: 'extra' },
    stacks: new Map([
      ['3,3', { rings: [1, 2], height: 2 }],
      ['1,1', { rings: [2], height: 1 }],
      ['2,2', { rings: [1], height: 1 }],
    ]),
    markers: new Map([
      ['5,5', { player: 1 }],
      ['4,4', { player: 2 }],
    ]),
    collapsedSpaces: new Map([
      ['7,7', 1],
      ['6,6', 2],
    ]),
    territories: new Map([
      ['t2', { id: 't2', spaces: ['7,7'] }],
      ['t1', { id: 't1', spaces: ['6,6'] }],
    ]),
    formedLines: [{ id: 'line-b' }, { id: 'line-a' }],
    eliminatedRings: { 1: 2, 2: 5 },
  } as unknown as BoardState;
}

type BoardMapKey = 'stacks' | 'markers' | 'collapsedSpaces' | 'territories';
const MAP_FIELDS: BoardMapKey[] = ['stacks', 'markers', 'collapsedSpaces', 'territories'];

function boardMap(board: BoardState, field: BoardMapKey): Map<string, unknown> {
  return board[field] as unknown as Map<string, unknown>;
}

// createGameStateSnapshot reads board, moveHistory, history, players and spectators. The other
// fields (id, currentPlayer, gameStatus, rngSeed, timeControl) must be copied by reference.
function makeState(): GameState {
  return {
    id: 'game-1',
    currentPlayer: 2,
    gameStatus: 'active',
    rngSeed: 77,
    timeControl: { initialTime: 600 },
    board: makeBoard(),
    moveHistory: [{ id: 'm1' }, { id: 'm2' }],
    history: [{ id: 'h1' }],
    players: [
      { playerNumber: 1, type: 'human', username: 'one', profile: { rating: 1200 } },
      { playerNumber: 2, type: 'ai', username: 'two', profile: { rating: 1500 } },
    ],
    spectators: ['s1', 's2'],
  } as unknown as GameState;
}

// Helpers below read only players[].playerNumber and players[].type.
function playersState(players: Array<{ playerNumber: number; type: string }>): GameState {
  return { players } as unknown as GameState;
}

// validateGameStateConsistency reads only board.stacks, board.markers and board.collapsedSpaces.
function boardWith(parts: {
  stacks?: string[];
  markers?: string[];
  collapsed?: string[];
}): GameState {
  return {
    board: {
      stacks: new Map((parts.stacks ?? []).map((k) => [k, { rings: [1] }])),
      markers: new Map((parts.markers ?? []).map((k) => [k, { player: 1 }])),
      collapsedSpaces: new Map((parts.collapsed ?? []).map((k) => [k, 1])),
    },
  } as unknown as GameState;
}

describe('createInitialPerTurnState / resetPerTurnState', () => {
  it('returns the seven documented defaults', () => {
    expect(createInitialPerTurnState()).toStrictEqual({
      hasPlacedThisTurn: false,
      mustMoveFromStackKey: undefined,
      selectedStackKey: undefined,
      ringsPlacedThisTurn: 0,
      placementPositionThisTurn: undefined,
      pendingLineRewardElimination: false,
      pendingTerritorySelfElimination: false,
    });
    expect(Object.keys(createInitialPerTurnState()).sort()).toEqual([
      'hasPlacedThisTurn',
      'mustMoveFromStackKey',
      'pendingLineRewardElimination',
      'pendingTerritorySelfElimination',
      'placementPositionThisTurn',
      'ringsPlacedThisTurn',
      'selectedStackKey',
    ]);
  });

  it('two calls give equal but distinct objects', () => {
    const first = createInitialPerTurnState();
    const second = createInitialPerTurnState();
    expect(first).not.toBe(second);
    expect(first).toStrictEqual(second);
  });

  it('mutating one result does not change the next call', () => {
    const first = createInitialPerTurnState();
    first.hasPlacedThisTurn = true;
    first.ringsPlacedThisTurn = 3;
    first.mustMoveFromStackKey = '1,1';
    const next = createInitialPerTurnState();
    expect(next.hasPlacedThisTurn).toBe(false);
    expect(next.ringsPlacedThisTurn).toBe(0);
    expect(next.mustMoveFromStackKey).toBeUndefined();
  });

  it('resetPerTurnState equals the initial state', () => {
    expect(resetPerTurnState()).toStrictEqual(createInitialPerTurnState());
  });

  it('resetPerTurnState returns a new object on each call', () => {
    const first = resetPerTurnState();
    first.pendingLineRewardElimination = true;
    first.selectedStackKey = '2,2';
    const second = resetPerTurnState();
    expect(second).not.toBe(first);
    expect(second.pendingLineRewardElimination).toBe(false);
    expect(second.selectedStackKey).toBeUndefined();
  });
});

describe('cloneBoardState', () => {
  it('returns a new object', () => {
    const board = makeBoard();
    expect(cloneBoardState(board)).not.toBe(board);
  });

  it.each(MAP_FIELDS)('%s is a new Map with the same entries in the same order', (field) => {
    const board = makeBoard();
    const clone = cloneBoardState(board);
    expect(boardMap(clone, field)).toBeInstanceOf(Map);
    expect(boardMap(clone, field)).not.toBe(boardMap(board, field));
    expect([...boardMap(clone, field).entries()]).toEqual([...boardMap(board, field).entries()]);
  });

  it('keeps the stacks insertion order 3,3 then 1,1 then 2,2', () => {
    expect([...cloneBoardState(makeBoard()).stacks.keys()]).toEqual(['3,3', '1,1', '2,2']);
  });

  it('formedLines is a new array with the same elements by reference', () => {
    const board = makeBoard();
    const clone = cloneBoardState(board);
    expect(clone.formedLines).not.toBe(board.formedLines);
    expect(clone.formedLines).toEqual([{ id: 'line-b' }, { id: 'line-a' }]);
    expect(clone.formedLines[0]).toBe(board.formedLines[0]);
    expect(clone.formedLines[1]).toBe(board.formedLines[1]);
  });

  it('eliminatedRings is a new object with the same entries', () => {
    const board = makeBoard();
    const clone = cloneBoardState(board);
    expect(clone.eliminatedRings).not.toBe(board.eliminatedRings);
    expect(clone.eliminatedRings).toStrictEqual({ 1: 2, 2: 5 });
  });

  it('copies every other board field by reference', () => {
    const board = makeBoard();
    // Casts: view both boards as plain records so the extra fields size, type, extraRef (not in BoardState) can be read.
    const clone = cloneBoardState(board) as unknown as Record<string, unknown>;
    const source = board as unknown as Record<string, unknown>;
    expect(clone.size).toBe(8);
    expect(clone.type).toBe('square8');
    expect(clone.extraRef).toBe(source.extraRef);
  });

  it('has exactly the same keys as the input board', () => {
    expect(Object.keys(cloneBoardState(makeBoard())).sort()).toEqual([
      'collapsedSpaces',
      'eliminatedRings',
      'extraRef',
      'formedLines',
      'markers',
      'size',
      'stacks',
      'territories',
      'type',
    ]);
  });

  it.each(MAP_FIELDS)('adding a key to the clone %s does not add it to the original', (field) => {
    const board = makeBoard();
    const clone = cloneBoardState(board);
    boardMap(clone, field).set('9,9', { added: true });
    expect(boardMap(clone, field).has('9,9')).toBe(true);
    expect(boardMap(board, field).has('9,9')).toBe(false);
  });

  it.each(MAP_FIELDS)('deleting a key from the clone %s keeps it in the original', (field) => {
    const board = makeBoard();
    const clone = cloneBoardState(board);
    const firstKey = [...boardMap(board, field).keys()][0];
    boardMap(clone, field).delete(firstKey);
    expect(boardMap(board, field).has(firstKey)).toBe(true);
  });

  it('pushing to the clone formedLines does not change the original', () => {
    const board = makeBoard();
    const clone = cloneBoardState(board);
    // Cast: the literal { id } holds only what this test needs; it stands in for a formed line.
    clone.formedLines.push({ id: 'line-c' } as unknown as BoardState['formedLines'][number]);
    expect(clone.formedLines).toHaveLength(3);
    expect(board.formedLines).toHaveLength(2);
  });

  it('setting a key on the clone eliminatedRings does not change the original', () => {
    const board = makeBoard();
    const clone = cloneBoardState(board);
    clone.eliminatedRings[3] = 9;
    clone.eliminatedRings[1] = 100;
    expect(board.eliminatedRings).toStrictEqual({ 1: 2, 2: 5 });
  });

  it('is shallow: the stack object under a key is the same object in both Maps', () => {
    const board = makeBoard();
    const clone = cloneBoardState(board);
    expect(clone.stacks.get('3,3')).toBe(board.stacks.get('3,3'));
    expect(clone.stacks.get('1,1')).toBe(board.stacks.get('1,1'));
    expect(clone.markers.get('5,5')).toBe(board.markers.get('5,5'));
    expect(clone.territories.get('t1')).toBe(board.territories.get('t1'));
  });

  it('mutating a stack rings array through the clone changes the original', () => {
    const board = makeBoard();
    const clone = cloneBoardState(board);
    // Casts: the stack literals in makeBoard() hold rings and height, so reading .rings through this narrow type is safe.
    const viaClone = clone.stacks.get('3,3') as unknown as { rings: number[] };
    const viaOriginal = board.stacks.get('3,3') as unknown as { rings: number[] };
    viaClone.rings.push(7);
    expect(viaOriginal.rings).toEqual([1, 2, 7]);
  });
});

describe('createGameStateSnapshot', () => {
  it('returns a new state object', () => {
    const state = makeState();
    expect(createGameStateSnapshot(state)).not.toBe(state);
  });

  it('board is a clone: a new object with new Maps and the same entries', () => {
    const state = makeState();
    const snapshot = createGameStateSnapshot(state);
    expect(snapshot.board).not.toBe(state.board);
    for (const field of MAP_FIELDS) {
      expect(boardMap(snapshot.board, field)).not.toBe(boardMap(state.board, field));
      expect([...boardMap(snapshot.board, field).entries()]).toEqual([
        ...boardMap(state.board, field).entries(),
      ]);
    }
    expect(snapshot.board.formedLines).not.toBe(state.board.formedLines);
    expect(snapshot.board.eliminatedRings).not.toBe(state.board.eliminatedRings);
    expect(snapshot.board.eliminatedRings).toStrictEqual({ 1: 2, 2: 5 });
  });

  it('board stacks are shared objects, as in cloneBoardState', () => {
    const state = makeState();
    const snapshot = createGameStateSnapshot(state);
    expect(snapshot.board.stacks.get('3,3')).toBe(state.board.stacks.get('3,3'));
  });

  it.each(['moveHistory', 'history', 'spectators'] as const)(
    '%s is a new array with the same elements by reference',
    (field) => {
      const state = makeState();
      const snapshot = createGameStateSnapshot(state);
      const original = state[field] as unknown[];
      const copy = snapshot[field] as unknown[];
      expect(copy).not.toBe(original);
      expect(copy).toEqual(original);
      expect(copy).toHaveLength(original.length);
      copy.forEach((element, i) => expect(element).toBe(original[i]));
    }
  );

  it('pushing to a snapshot array does not change the original', () => {
    const state = makeState();
    const snapshot = createGameStateSnapshot(state);
    (snapshot.moveHistory as unknown[]).push({ id: 'm3' });
    (snapshot.history as unknown[]).push({ id: 'h2' });
    (snapshot.spectators as unknown[]).push('s3');
    expect(state.moveHistory).toHaveLength(2);
    expect(state.history).toHaveLength(1);
    expect(state.spectators).toHaveLength(2);
  });

  it('empty arrays give new empty arrays', () => {
    const state = makeState();
    state.moveHistory = [];
    state.history = [];
    state.players = [];
    state.spectators = [];
    const snapshot = createGameStateSnapshot(state);
    expect(snapshot.moveHistory).toEqual([]);
    expect(snapshot.moveHistory).not.toBe(state.moveHistory);
    expect(snapshot.history).not.toBe(state.history);
    expect(snapshot.players).toEqual([]);
    expect(snapshot.players).not.toBe(state.players);
    expect(snapshot.spectators).not.toBe(state.spectators);
  });

  it('players is a new array of new player objects equal to the originals', () => {
    const state = makeState();
    const snapshot = createGameStateSnapshot(state);
    expect(snapshot.players).not.toBe(state.players);
    expect(snapshot.players).toHaveLength(2);
    expect(snapshot.players[0]).not.toBe(state.players[0]);
    expect(snapshot.players[1]).not.toBe(state.players[1]);
    expect(snapshot.players).toStrictEqual(state.players);
  });

  it('mutating a snapshot player does not change the original player', () => {
    const state = makeState();
    const snapshot = createGameStateSnapshot(state);
    snapshot.players[0].username = 'changed';
    expect(state.players[0].username).toBe('one');
  });

  it('a nested object inside a player is shared with the original', () => {
    const state = makeState();
    const snapshot = createGameStateSnapshot(state);
    // Casts: makeState() players carry a profile object (not in the Player type); these narrow to that literal's shape.
    const original = state.players[1] as unknown as { profile: { rating: number } };
    const copy = snapshot.players[1] as unknown as { profile: { rating: number } };
    expect(copy.profile).toBe(original.profile);
    copy.profile.rating = 1;
    expect(original.profile.rating).toBe(1);
  });

  it('copies the other fields by reference', () => {
    const state = makeState();
    const snapshot = createGameStateSnapshot(state) as unknown as Record<string, unknown>;
    const source = state as unknown as Record<string, unknown>;
    expect(snapshot.id).toBe('game-1');
    expect(snapshot.currentPlayer).toBe(2);
    expect(snapshot.gameStatus).toBe('active');
    expect(snapshot.rngSeed).toBe(77);
    expect(snapshot.timeControl).toBe(source.timeControl);
  });

  it('does not mutate the input state', () => {
    const state = makeState();
    createGameStateSnapshot(state);
    expect(state).toStrictEqual(makeState());
  });
});

describe('getSerializedState', () => {
  let sentinel: Record<string, unknown>;

  beforeEach(() => {
    sentinel = { sentinel: 'SERIALIZED', version: 3 };
    mSerialize.mockReset();
    mSerialize.mockReturnValue(sentinel);
  });

  it('without rngSeed returns the same sentinel object', () => {
    const state = { id: 'g' } as unknown as GameState;
    expect(getSerializedState(state)).toBe(sentinel);
  });

  it('with rngSeed explicitly undefined returns the same sentinel object', () => {
    const state = { id: 'g', rngSeed: undefined } as unknown as GameState;
    expect(getSerializedState(state)).toBe(sentinel);
  });

  it('with rngSeed 12345 returns a new object equal to the sentinel plus rngSeed', () => {
    const state = { id: 'g', rngSeed: 12345 } as unknown as GameState;
    const result = getSerializedState(state);
    expect(result).not.toBe(sentinel);
    expect(result).toStrictEqual({ sentinel: 'SERIALIZED', version: 3, rngSeed: 12345 });
  });

  it('does not mutate the sentinel when adding rngSeed', () => {
    const state = { id: 'g', rngSeed: 12345 } as unknown as GameState;
    getSerializedState(state);
    expect(sentinel).toStrictEqual({ sentinel: 'SERIALIZED', version: 3 });
    expect('rngSeed' in sentinel).toBe(false);
  });

  it('rngSeed 0 is added (the check is !== undefined)', () => {
    const state = { id: 'g', rngSeed: 0 } as unknown as GameState;
    expect(getSerializedState(state)).toStrictEqual({
      sentinel: 'SERIALIZED',
      version: 3,
      rngSeed: 0,
    });
  });

  it('rngSeed null is added as null', () => {
    const state = { id: 'g', rngSeed: null } as unknown as GameState;
    expect(getSerializedState(state)).toStrictEqual({
      sentinel: 'SERIALIZED',
      version: 3,
      rngSeed: null,
    });
  });

  it('the state rngSeed overrides an rngSeed already in the serialized result', () => {
    sentinel.rngSeed = 999;
    const state = { id: 'g', rngSeed: 12345 } as unknown as GameState;
    expect(getSerializedState(state)).toStrictEqual({
      sentinel: 'SERIALIZED',
      version: 3,
      rngSeed: 12345,
    });
    expect(sentinel.rngSeed).toBe(999);
  });

  it('without a state rngSeed an rngSeed in the serialized result is kept', () => {
    sentinel.rngSeed = 999;
    const result = getSerializedState({ id: 'g' } as unknown as GameState);
    expect(result).toBe(sentinel);
    expect((result as unknown as { rngSeed: number }).rngSeed).toBe(999);
  });

  it('calls serializeGameState once with the same state object', () => {
    const state = { id: 'g', rngSeed: 5 } as unknown as GameState;
    getSerializedState(state);
    expect(mSerialize).toHaveBeenCalledTimes(1);
    expect(mSerialize.mock.calls[0]).toHaveLength(1);
    expect(mSerialize.mock.calls[0][0]).toBe(state);
  });

  it('two calls without rngSeed give the same sentinel twice', () => {
    const state = { id: 'g' } as unknown as GameState;
    expect(getSerializedState(state)).toBe(getSerializedState(state));
    expect(mSerialize).toHaveBeenCalledTimes(2);
  });
});

describe('getLpsTrackingStateForUI', () => {
  it('shows the player who alone made real moves for two turns or more', () => {
    const own = { roundIndex: 4 } as Parameters<typeof getLpsTrackingStateForUI>[0];
    const shown = (soloTurns: number) =>
      getLpsTrackingStateForUI(own, { idle: [], solo: 2, soloTurns });
    expect(shown(1)).toMatchObject({
      consecutiveExclusiveRounds: 0,
      consecutiveExclusivePlayer: null,
    });
    expect(shown(2)).toEqual({
      roundIndex: 4,
      consecutiveExclusiveRounds: 2,
      consecutiveExclusivePlayer: 2,
      exclusivePlayerForCompletedRound: 2,
    });
  });

  // The helper reads roundIndex, consecutiveExclusiveRounds, consecutiveExclusivePlayer and
  // exclusivePlayerForCompletedRound; currentRoundActorMask, currentRoundFirstPlayer and tag
  // are extra fields that must not be copied.
  function lps(fields: Record<string, unknown>): LpsTrackingState {
    return {
      currentRoundActorMask: new Map([[1, true]]),
      currentRoundFirstPlayer: 3,
      tag: 'extra',
      ...fields,
    } as unknown as LpsTrackingState;
  }

  it('copies the four fields with distinct values', () => {
    const result = getLpsTrackingStateForUI(
      lps({
        roundIndex: 7,
        consecutiveExclusiveRounds: 5,
        consecutiveExclusivePlayer: 4,
        exclusivePlayerForCompletedRound: 2,
      })
    );
    expect(result).toStrictEqual({
      roundIndex: 7,
      consecutiveExclusiveRounds: 5,
      consecutiveExclusivePlayer: 4,
      exclusivePlayerForCompletedRound: 2,
    });
  });

  it('passes nulls through', () => {
    const result = getLpsTrackingStateForUI(
      lps({
        roundIndex: 1,
        consecutiveExclusiveRounds: 0,
        consecutiveExclusivePlayer: null,
        exclusivePlayerForCompletedRound: null,
      })
    );
    expect(result).toStrictEqual({
      roundIndex: 1,
      consecutiveExclusiveRounds: 0,
      consecutiveExclusivePlayer: null,
      exclusivePlayerForCompletedRound: null,
    });
  });

  it('passes one null and one number through without swapping them', () => {
    expect(
      getLpsTrackingStateForUI(
        lps({
          roundIndex: 2,
          consecutiveExclusiveRounds: 3,
          consecutiveExclusivePlayer: null,
          exclusivePlayerForCompletedRound: 1,
        })
      )
    ).toStrictEqual({
      roundIndex: 2,
      consecutiveExclusiveRounds: 3,
      consecutiveExclusivePlayer: null,
      exclusivePlayerForCompletedRound: 1,
    });
    expect(
      getLpsTrackingStateForUI(
        lps({
          roundIndex: 2,
          consecutiveExclusiveRounds: 3,
          consecutiveExclusivePlayer: 4,
          exclusivePlayerForCompletedRound: null,
        })
      )
    ).toStrictEqual({
      roundIndex: 2,
      consecutiveExclusiveRounds: 3,
      consecutiveExclusivePlayer: 4,
      exclusivePlayerForCompletedRound: null,
    });
  });

  it('passes zeros through', () => {
    expect(
      getLpsTrackingStateForUI(
        lps({
          roundIndex: 0,
          consecutiveExclusiveRounds: 0,
          consecutiveExclusivePlayer: 0,
          exclusivePlayerForCompletedRound: 0,
        })
      )
    ).toStrictEqual({
      roundIndex: 0,
      consecutiveExclusiveRounds: 0,
      consecutiveExclusivePlayer: 0,
      exclusivePlayerForCompletedRound: 0,
    });
  });

  it('copies no other field of the input', () => {
    const result = getLpsTrackingStateForUI(
      lps({
        roundIndex: 7,
        consecutiveExclusiveRounds: 5,
        consecutiveExclusivePlayer: 4,
        exclusivePlayerForCompletedRound: 2,
      })
    );
    expect(Object.keys(result).sort()).toEqual([
      'consecutiveExclusivePlayer',
      'consecutiveExclusiveRounds',
      'exclusivePlayerForCompletedRound',
      'roundIndex',
    ]);
  });

  it('does not mutate the input', () => {
    const input = lps({
      roundIndex: 7,
      consecutiveExclusiveRounds: 5,
      consecutiveExclusivePlayer: 4,
      exclusivePlayerForCompletedRound: 2,
    });
    getLpsTrackingStateForUI(input);
    expect(input).toStrictEqual(
      lps({
        roundIndex: 7,
        consecutiveExclusiveRounds: 5,
        consecutiveExclusivePlayer: 4,
        exclusivePlayerForCompletedRound: 2,
      })
    );
  });
});

describe('validateGameStateConsistency', () => {
  it('a consistent board gives []', () => {
    const state = boardWith({ stacks: ['1,1', '2,2'], markers: ['3,3'], collapsed: ['4,4'] });
    expect(validateGameStateConsistency(state)).toEqual([]);
  });

  it('empty Maps give []', () => {
    expect(validateGameStateConsistency(boardWith({}))).toEqual([]);
  });

  it('a stack on a collapsed space gives only the first message', () => {
    expect(
      validateGameStateConsistency(boardWith({ stacks: ['2,3'], collapsed: ['2,3'] }))
    ).toEqual(['stack present on collapsed space at 2,3']);
  });

  it('a stack and a marker on one key give only the second message', () => {
    expect(validateGameStateConsistency(boardWith({ stacks: ['4,1'], markers: ['4,1'] }))).toEqual([
      'stack and marker coexist at 4,1',
    ]);
  });

  it('a marker on a collapsed space with no stack gives only the third message', () => {
    expect(
      validateGameStateConsistency(boardWith({ markers: ['5,6'], collapsed: ['5,6'] }))
    ).toEqual(['marker present on collapsed space at 5,6']);
  });

  it('one key violating all three gives three messages in order 1, 2, 3', () => {
    expect(
      validateGameStateConsistency(
        boardWith({ stacks: ['0,0'], markers: ['0,0'], collapsed: ['0,0'] })
      )
    ).toEqual([
      'stack present on collapsed space at 0,0',
      'stack and marker coexist at 0,0',
      'marker present on collapsed space at 0,0',
    ]);
  });

  it('violations on different keys are listed invariant by invariant', () => {
    const state = boardWith({
      stacks: ['A', 'B'],
      markers: ['B', 'C'],
      collapsed: ['A', 'C'],
    });
    expect(validateGameStateConsistency(state)).toEqual([
      'stack present on collapsed space at A',
      'stack and marker coexist at B',
      'marker present on collapsed space at C',
    ]);
  });

  it('two keys violating invariant 1 follow the stacks Map insertion order', () => {
    const state = boardWith({ stacks: ['9,9', '1,1', '5,5'], collapsed: ['1,1', '9,9'] });
    expect(validateGameStateConsistency(state)).toEqual([
      'stack present on collapsed space at 9,9',
      'stack present on collapsed space at 1,1',
    ]);
  });

  it('two keys violating invariant 2 follow the stacks Map insertion order', () => {
    const state = boardWith({ stacks: ['8,8', '2,2'], markers: ['2,2', '8,8'] });
    expect(validateGameStateConsistency(state)).toEqual([
      'stack and marker coexist at 8,8',
      'stack and marker coexist at 2,2',
    ]);
  });

  it('two keys violating invariant 3 follow the markers Map insertion order', () => {
    const state = boardWith({ markers: ['7,7', '3,3'], collapsed: ['3,3', '7,7'] });
    expect(validateGameStateConsistency(state)).toEqual([
      'marker present on collapsed space at 7,7',
      'marker present on collapsed space at 3,3',
    ]);
  });

  it('returns a new array on each call', () => {
    const state = boardWith({ stacks: ['1,1'], collapsed: ['1,1'] });
    const first = validateGameStateConsistency(state);
    const second = validateGameStateConsistency(state);
    expect(first).not.toBe(second);
    expect(first).toEqual(second);
    first.push('extra');
    expect(validateGameStateConsistency(state)).toEqual([
      'stack present on collapsed space at 1,1',
    ]);
  });

  it('does not mutate the board', () => {
    const parts = { stacks: ['A', 'B'], markers: ['B', 'C'], collapsed: ['A', 'C'] };
    const state = boardWith(parts);
    validateGameStateConsistency(state);
    expect(state).toStrictEqual(boardWith(parts));
  });
});

describe('isInteractivePhase', () => {
  it.each(INTERACTIVE_PHASES)('%s is interactive', (phase) => {
    expect(isInteractivePhase(phase)).toBe(true);
  });

  it.each(NON_INTERACTIVE_PHASES)('%s is not interactive', (phase) => {
    expect(isInteractivePhase(phase)).toBe(false);
  });

  it.each(['', 'unknown_phase', 'Movement'])('unknown string %p is not interactive', (phase) => {
    // Cast: a string outside the GamePhase union, to see the helper reject it.
    expect(isInteractivePhase(phase as unknown as GameState['currentPhase'])).toBe(false);
  });
});

describe('isGameActive / getCurrentPlayer', () => {
  it('is true for active', () => {
    expect(isGameActive({ gameStatus: 'active' } as unknown as GameState)).toBe(true);
  });

  it.each(NON_ACTIVE_STATUSES)('is false for %s', (gameStatus) => {
    expect(isGameActive({ gameStatus } as unknown as GameState)).toBe(false);
  });

  it('is false for a status outside the union', () => {
    // Cast: a string outside the GameStatus union.
    expect(isGameActive({ gameStatus: 'ACTIVE' } as unknown as GameState)).toBe(false);
  });

  it('getCurrentPlayer returns currentPlayer', () => {
    expect(getCurrentPlayer({ currentPlayer: 3 } as unknown as GameState)).toBe(3);
    expect(getCurrentPlayer({ currentPlayer: 1 } as unknown as GameState)).toBe(1);
  });
});

describe('isHumanPlayer / isAIPlayer', () => {
  // Players listed in the order 2, 1 so a lookup by array index gives the wrong answer.
  const state = playersState([
    { playerNumber: 2, type: 'ai' },
    { playerNumber: 1, type: 'human' },
  ]);

  it('player 1 is human and not AI', () => {
    expect(isHumanPlayer(state, 1)).toBe(true);
    expect(isAIPlayer(state, 1)).toBe(false);
  });

  it('player 2 is AI and not human', () => {
    expect(isHumanPlayer(state, 2)).toBe(false);
    expect(isAIPlayer(state, 2)).toBe(true);
  });

  it.each([0, 3, 9, -1])('unknown player number %p is neither human nor AI', (n) => {
    expect(isHumanPlayer(state, n)).toBe(false);
    expect(isAIPlayer(state, n)).toBe(false);
  });

  it('a player whose type is neither human nor ai is both false', () => {
    // Cast: type 'bot' is outside PlayerType ('human' | 'ai').
    const odd = playersState([{ playerNumber: 1, type: 'bot' }]);
    expect(isHumanPlayer(odd, 1)).toBe(false);
    expect(isAIPlayer(odd, 1)).toBe(false);
  });

  it('an empty players array gives false for both', () => {
    const empty = playersState([]);
    expect(isHumanPlayer(empty, 1)).toBe(false);
    expect(isAIPlayer(empty, 1)).toBe(false);
  });

  // A list with a repeated playerNumber is not something a real game is expected to produce;
  // these tests only pin that the first matching entry decides.
  const duplicated = playersState([
    { playerNumber: 1, type: 'human' },
    { playerNumber: 2, type: 'ai' },
    { playerNumber: 1, type: 'ai' },
  ]);

  it('with a duplicated player number the first entry decides: human', () => {
    expect(isHumanPlayer(duplicated, 1)).toBe(true);
  });

  it('with a duplicated player number the first entry decides: not AI', () => {
    expect(isAIPlayer(duplicated, 1)).toBe(false);
  });

  it('with a duplicated player number the first entry decides: AI first', () => {
    const aiFirst = playersState([
      { playerNumber: 3, type: 'ai' },
      { playerNumber: 3, type: 'human' },
    ]);
    expect(isAIPlayer(aiFirst, 3)).toBe(true);
    expect(isHumanPlayer(aiFirst, 3)).toBe(false);
  });
});

describe('getNextPlayerNumber', () => {
  const ids = (nums: number[]) =>
    playersState(nums.map((n) => ({ playerNumber: n, type: 'human' })));

  it.each([
    [1, 2],
    [2, 3],
    [3, 1],
  ])('players [1,2,3]: %i is followed by %i', (current, expected) => {
    expect(getNextPlayerNumber(ids([1, 2, 3]), current)).toBe(expected);
  });

  it.each([
    [3, 1],
    [1, 4],
    [4, 3],
  ])('players [3,1,4] follow array order: %i is followed by %i', (current, expected) => {
    expect(getNextPlayerNumber(ids([3, 1, 4]), current)).toBe(expected);
  });

  it('a single player is followed by itself', () => {
    expect(getNextPlayerNumber(ids([2]), 2)).toBe(2);
  });

  it('an unknown current returns the first player in the array', () => {
    expect(getNextPlayerNumber(ids([3, 1, 4]), 9)).toBe(3);
    expect(getNextPlayerNumber(ids([2, 1]), 0)).toBe(2);
  });

  it('an unknown current with a single player returns that player', () => {
    expect(getNextPlayerNumber(ids([5]), 9)).toBe(5);
  });

  it('an empty players array throws a TypeError', () => {
    expect(() => getNextPlayerNumber(ids([]), 1)).toThrow(TypeError);
  });

  it('with a duplicated player number the first index is used', () => {
    // Not a list a real game is expected to produce. Index 0 is used (next is 2); the last
    // match, index 2, would wrap to 1.
    const duplicated = playersState([
      { playerNumber: 1, type: 'human' },
      { playerNumber: 2, type: 'ai' },
      { playerNumber: 1, type: 'ai' },
    ]);
    expect(getNextPlayerNumber(duplicated, 1)).toBe(2);
  });

  it('does not mutate the players array', () => {
    const state = ids([3, 1, 4]);
    getNextPlayerNumber(state, 3);
    getNextPlayerNumber(state, 3);
    expect(state.players.map((p) => p.playerNumber)).toEqual([3, 1, 4]);
  });
});
