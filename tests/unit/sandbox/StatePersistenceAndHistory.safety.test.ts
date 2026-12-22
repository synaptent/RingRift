/**
 * Safety & correctness regression tests for statePersistence and sandboxHistoryManager.
 */

import {
  exportScenarioToFile,
  importScenarioFromFile,
  saveCurrentGameState,
} from '../../../src/client/sandbox/statePersistence';
import {
  cloneGameState,
  getStateAtMoveIndex,
  rebuildSnapshotsFromMoveHistory,
  type HistoryManagerHooks,
} from '../../../src/client/sandbox/sandboxHistoryManager';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';
import { createTestGameState } from '../../utils/fixtures';
import { serializeGameState } from '../../../src/shared/engine/contracts/serialization';

describe('statePersistence safety invariants', () => {
  it('uses a clean fallback filename instead of trailing underscore when scenario name has no ASCII alphanumerics', () => {
    const oldCreate = URL.createObjectURL;
    const oldRevoke = URL.revokeObjectURL;
    URL.createObjectURL = jest.fn(() => 'blob:test');
    URL.revokeObjectURL = jest.fn();

    let downloadedName = '';
    const clickSpy = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement
    ) {
      downloadedName = this.download;
    });

    try {
      const scenario: LoadableScenario = {
        id: 'test-1',
        name: '!!!   ???',
        description: 'Punctuation-only name',
        category: 'custom',
        tags: [],
        boardType: 'square8',
        playerCount: 2,
        source: 'custom',
        state: serializeGameState(createTestGameState({ currentPlayer: 1 })),
      };
      exportScenarioToFile(scenario);
      expect(downloadedName).toBe('ringrift_scenario_scenario.json');
    } finally {
      clickSpy.mockRestore();
      URL.createObjectURL = oldCreate;
      URL.revokeObjectURL = oldRevoke;
    }
  });

  it('rejects whitespace-only id or name on imported scenarios', async () => {
    const validState = serializeGameState(createTestGameState({ currentPlayer: 1 }));
    const whitespacePayload = {
      id: '   ',
      name: '   ',
      boardType: 'square8',
      playerCount: 2,
      state: validState,
    };

    const file = { text: async () => JSON.stringify(whitespacePayload) } as File;
    await expect(importScenarioFromFile(file)).rejects.toThrow(/Invalid scenario file/i);
  });

  it('falls back to default scenario name when saveCurrentGameState receives whitespace-only name', () => {
    const state = createTestGameState({ currentPlayer: 1 });
    const saved = saveCurrentGameState(state, { name: '   ' });
    expect(saved.name.trim().length).toBeGreaterThan(0);
    expect(saved.name).toMatch(/^Saved Game - /);
    localStorage.clear();
  });
});

describe('sandboxHistoryManager safety invariants', () => {
  it('returns null instead of crashing on non-integer or NaN moveIndex', () => {
    const state = createTestGameState({ currentPlayer: 1 });
    const snap1 = cloneGameState(state);
    const snap2 = cloneGameState(state);
    state.moveHistory = [
      { type: 'place_ring', player: 1 } as never,
      { type: 'place_ring', player: 2 } as never,
      { type: 'place_ring', player: 1 } as never,
    ];

    const hooks: HistoryManagerHooks = {
      getGameState: () => state,
      updateGameState: jest.fn(),
      getStateSnapshots: () => [snap1, snap2],
      setStateSnapshots: jest.fn(),
      getInitialStateSnapshot: () => snap1,
      setInitialStateSnapshot: jest.fn(),
    };

    expect(getStateAtMoveIndex(hooks, 1.5)).toBeNull();
    expect(getStateAtMoveIndex(hooks, Number.NaN)).toBeNull();
    expect(getStateAtMoveIndex(hooks, Number.POSITIVE_INFINITY)).toBeNull();
  });

  it('deep-clones stack rings, markers, territories, and formedLines so later mutations cannot corrupt history snapshots', () => {
    const state = createTestGameState({ currentPlayer: 1 });
    state.board.stacks.set('0,0', {
      position: { x: 0, y: 0 },
      rings: [1, 2],
      stackHeight: 2,
      capHeight: 1,
      controllingPlayer: 1,
    });
    state.board.markers.set('1,1', {
      player: 1,
      position: { x: 1, y: 1 },
      type: 'regular',
    });
    state.board.territories.set('t1', {
      id: 't1',
      spaces: [{ x: 2, y: 2 }],
      controllingPlayer: 1,
      isDisconnected: false,
    });
    state.board.formedLines.push({
      player: 1,
      positions: [{ x: 3, y: 3 }],
      length: 1,
      direction: { x: 1, y: 0 },
    });

    const snapshot = cloneGameState(state);

    // Mutate live state's nested objects in place
    const liveStack = state.board.stacks.get('0,0');
    const liveMarker = state.board.markers.get('1,1');
    const liveTerritory = state.board.territories.get('t1');
    if (!liveStack || !liveMarker || !liveTerritory) {
      throw new Error('Expected live board fixtures to exist');
    }
    liveStack.rings.push(1);
    liveStack.stackHeight = 3;
    liveMarker.player = 2;
    liveTerritory.spaces.push({ x: 2, y: 3 });
    state.board.formedLines[0].positions.push({ x: 4, y: 3 });

    // Historical snapshot MUST remain untouched
    expect(snapshot.board.stacks.get('0,0')?.rings).toEqual([1, 2]);
    expect(snapshot.board.stacks.get('0,0')?.stackHeight).toBe(2);
    expect(snapshot.board.markers.get('1,1')?.player).toBe(1);
    expect(snapshot.board.territories.get('t1')?.spaces).toEqual([{ x: 2, y: 2 }]);
    expect(snapshot.board.formedLines[0].positions).toEqual([{ x: 3, y: 3 }]);
  });

  it('clears stale snapshots if rebuildSnapshotsFromMoveHistory fails on invalid boardType', () => {
    const state = createTestGameState({ currentPlayer: 1 });
    const staleSnap = cloneGameState(state);
    let snapshots = [staleSnap];
    let initial: ReturnType<typeof cloneGameState> | null = staleSnap;

    const hooks: HistoryManagerHooks = {
      getGameState: () => state,
      updateGameState: jest.fn(),
      getStateSnapshots: () => snapshots,
      setStateSnapshots: (next) => {
        snapshots = next;
      },
      getInitialStateSnapshot: () => initial,
      setInitialStateSnapshot: (next) => {
        initial = next;
      },
    };

    const corruptFinal = {
      ...state,
      boardType: 'nonexistent_board' as never,
      moveHistory: [{ type: 'place_ring', player: 1 } as never],
    };

    rebuildSnapshotsFromMoveHistory(hooks, corruptFinal);
    expect(snapshots).toEqual([]);
    expect(initial).toBeNull();
  });
});
