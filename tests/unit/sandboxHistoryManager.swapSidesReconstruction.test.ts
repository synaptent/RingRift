import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type { SandboxInteractionHandler } from '../../src/client/sandbox/ClientSandboxEngine';
import {
  rebuildSnapshotsFromMoveHistory,
  type HistoryManagerHooks,
} from '../../src/client/sandbox/sandboxHistoryManager';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { shouldOfferSwapSides } from '../../src/shared/engine/swapSidesHelpers';
import type { GameState, Move } from '../../src/shared/types/game';

const handler: SandboxInteractionHandler = {
  async requestChoice(choice) {
    return {
      choiceId: choice.id,
      playerNumber: choice.playerNumber,
      choiceType: choice.type,
      selectedOption: choice.options[0],
    } as unknown as Awaited<ReturnType<SandboxInteractionHandler['requestChoice']>>;
  },
};

const identitiesBySeat = (state: GameState | null) =>
  state
    ? [...state.players]
        .sort((a, b) => a.playerNumber - b.playerNumber)
        .map((p) => ({ seat: p.playerNumber, id: p.id, username: p.username }))
    : null;

const EXPECTED_PRE_SWAP = [
  { seat: 1, id: 'alice-id', username: 'Alice' },
  { seat: 2, id: 'bob-id', username: 'Bob' },
];

const EXPECTED_POST_SWAP = [
  { seat: 1, id: 'bob-id', username: 'Bob' },
  { seat: 2, id: 'alice-id', username: 'Alice' },
];

async function playLiveSwapSidesGame() {
  const config = {
    boardType: 'square8' as const,
    numPlayers: 2,
    playerKinds: ['human', 'human'] as Array<'human' | 'ai'>,
  };
  const engine = new ClientSandboxEngine({ config, interactionHandler: handler });

  const engineAny = engine as unknown as { gameState: GameState };
  engineAny.gameState = {
    ...engineAny.gameState,
    rulesOptions: { ...engineAny.gameState.rulesOptions, swapRuleEnabled: true },
    players: engineAny.gameState.players.map((p) =>
      p.playerNumber === 1
        ? { ...p, id: 'alice-id', username: 'Alice' }
        : { ...p, id: 'bob-id', username: 'Bob' }
    ),
  };

  await engine.handleHumanCellClick({ x: 3, y: 4 }); // P1 place_ring
  await engine.handleHumanCellClick({ x: 3, y: 2 }); // P1 move_stack -> auto no_line, no_territory

  const beforeSwap = engine.getGameState();
  expect(shouldOfferSwapSides(beforeSwap)).toBe(true);
  const swapIndex = beforeSwap.moveHistory.length;

  expect(engine.applySwapSidesForCurrentPlayer()).toBe(true);

  await engine.handleHumanCellClick({ x: 5, y: 5 }); // P2 place_ring

  const finalState = engine.getGameState();
  return { config, finalState, swapIndex };
}

/**
 * Construct a strict single-swap finalState independent of whether
 * ClientSandboxEngine.applySwapSidesForCurrentPlayer() double-appended swap_sides.
 * This decouples the fallback-reconstruction / waiting-startState bugs in
 * sandboxHistoryManager.ts from the live writer bug in ClientSandboxEngine.ts.
 */
async function buildStrictSingleSwapFinalState() {
  const { config, finalState, swapIndex } = await playLiveSwapSidesGame();
  let seenSwap = false;
  const dedupedMoves: Move[] = [];
  for (const m of finalState.moveHistory) {
    if (m.type === 'swap_sides') {
      if (seenSwap) continue;
      seenSwap = true;
    }
    dedupedMoves.push({ ...m, moveNumber: dedupedMoves.length + 1 });
  }
  const strictFinal: GameState = {
    ...finalState,
    moveHistory: dedupedMoves,
  };
  expect(strictFinal.moveHistory.filter((m) => m.type === 'swap_sides')).toHaveLength(1);
  expect(strictFinal.moveHistory[swapIndex]?.type).toBe('swap_sides');
  return { config, finalState: strictFinal, swapIndex };
}

describe('sandbox swap_sides writer & fallback reconstruction regressions (RR152-3)', () => {
  it('records swap_sides exactly once in both moveHistory and history during live sandbox play', async () => {
    const { finalState, swapIndex } = await playLiveSwapSidesGame();

    // Fails on unpatched origin/main (d375d1ffe), where applySwapSidesForCurrentPlayer()
    // appends swap_sides to moveHistory AND calls appendHistoryEntry() without skipMoveHistory.
    expect(finalState.moveHistory.filter((m) => m.type === 'swap_sides')).toHaveLength(1);
    expect(finalState.history.filter((h) => h.action.type === 'swap_sides')).toHaveLength(1);
    expect(finalState.moveHistory[swapIndex]?.type).toBe('swap_sides');
    expect(finalState.moveHistory).toHaveLength(swapIndex + 2);
  });

  it('preserves pre-swap and post-swap player identities across fallback reconstruction on a strict single-swap save', async () => {
    const { config, finalState, swapIndex } = await buildStrictSingleSwapFinalState();
    expect(identitiesBySeat(finalState)).toEqual(EXPECTED_POST_SWAP);

    // Reload serialized final position (preserving identities as in private saves) with NO playback.
    const serialized = serializeGameState(finalState);
    const saved = JSON.parse(
      JSON.stringify({
        ...serialized,
        players: serialized.players.map((sp) => {
          const orig = finalState.players.find((p) => p.playerNumber === sp.playerNumber);
          return orig ? { ...sp, id: orig.id, username: orig.username } : sp;
        }),
      })
    );
    const reloaded = new ClientSandboxEngine({ config, interactionHandler: handler });
    reloaded.initFromSerializedState(saved, ['human', 'human'], handler);

    // Fails independently on unpatched sandboxHistoryManager.ts (even with writer fix applied):
    // step 0 inherits post-swap Bob/Alice and replaying swap_sides double-swaps back to Alice/Bob.
    expect(identitiesBySeat(reloaded.getStateAtMoveIndex(0))).toEqual(EXPECTED_PRE_SWAP);
    expect(identitiesBySeat(reloaded.getStateAtMoveIndex(swapIndex))).toEqual(EXPECTED_PRE_SWAP);
    expect(identitiesBySeat(reloaded.getStateAtMoveIndex(swapIndex + 1))).toEqual(
      EXPECTED_POST_SWAP
    );

    // Inspect rebuildSnapshotsFromMoveHistory directly (bypassing getStateAtMoveIndex's last-index shortcut).
    let initialSnapshot: GameState | null = null;
    let storedSnapshots: GameState[] = [];
    const updateGameState = jest.fn();
    const hooks: HistoryManagerHooks = {
      getGameState: () => finalState,
      updateGameState,
      getStateSnapshots: () => storedSnapshots,
      setStateSnapshots: (snaps) => {
        storedSnapshots = snaps;
      },
      getInitialStateSnapshot: () => initialSnapshot,
      setInitialStateSnapshot: (snap) => {
        initialSnapshot = snap;
      },
    };

    rebuildSnapshotsFromMoveHistory(hooks, finalState);

    expect(updateGameState).not.toHaveBeenCalled();
    expect(storedSnapshots).toHaveLength(finalState.moveHistory.length);
    expect(identitiesBySeat(initialSnapshot)).toEqual(EXPECTED_PRE_SWAP);
    expect(identitiesBySeat(storedSnapshots[swapIndex - 1])).toEqual(EXPECTED_PRE_SWAP);
    expect(identitiesBySeat(storedSnapshots[swapIndex])).toEqual(EXPECTED_POST_SWAP);
    expect(identitiesBySeat(storedSnapshots[storedSnapshots.length - 1])).toEqual(
      EXPECTED_POST_SWAP
    );
  });

  it('replays cleanly from an explicit zero-move startState (waiting or active) without double-unswapping', async () => {
    const { finalState, swapIndex } = await buildStrictSingleSwapFinalState();

    const waitingStart = createInitialGameState(
      finalState.id,
      finalState.boardType,
      finalState.players.map((p) =>
        p.playerNumber === 1
          ? {
              ...p,
              id: 'alice-id',
              username: 'Alice',
              ringsInHand: 18,
              eliminatedRings: 0,
              territorySpaces: 0,
            }
          : {
              ...p,
              id: 'bob-id',
              username: 'Bob',
              ringsInHand: 18,
              eliminatedRings: 0,
              territorySpaces: 0,
            }
      ),
      finalState.timeControl,
      finalState.isRated,
      finalState.rngSeed,
      finalState.rulesOptions
    );
    expect(waitingStart.gameStatus).toBe('waiting');

    for (const explicitStart of [
      waitingStart,
      { ...waitingStart, gameStatus: 'active' as const },
    ]) {
      let initialSnapshot: GameState | null = null;
      let storedSnapshots: GameState[] = [];
      const updateGameState = jest.fn();
      const hooks: HistoryManagerHooks = {
        getGameState: () => finalState,
        updateGameState,
        getStateSnapshots: () => storedSnapshots,
        setStateSnapshots: (snaps) => {
          storedSnapshots = snaps;
        },
        getInitialStateSnapshot: () => initialSnapshot,
        setInitialStateSnapshot: (snap) => {
          initialSnapshot = snap;
        },
      };

      rebuildSnapshotsFromMoveHistory(hooks, finalState, explicitStart);

      expect(updateGameState).not.toHaveBeenCalled();
      // Fails independently for waitingStart on unpatched sandboxHistoryManager.ts (stops at move 4).
      expect(storedSnapshots).toHaveLength(finalState.moveHistory.length);
      expect(identitiesBySeat(initialSnapshot)).toEqual(EXPECTED_PRE_SWAP);
      expect(identitiesBySeat(storedSnapshots[swapIndex])).toEqual(EXPECTED_POST_SWAP);
      expect(identitiesBySeat(storedSnapshots[storedSnapshots.length - 1])).toEqual(
        EXPECTED_POST_SWAP
      );
    }
  });

  it('keeps identities unchanged for a normal no-swap game control', async () => {
    const config = {
      boardType: 'square8' as const,
      numPlayers: 2,
      playerKinds: ['human', 'human'] as Array<'human' | 'ai'>,
    };
    const engine = new ClientSandboxEngine({ config, interactionHandler: handler });
    const engineAny = engine as unknown as { gameState: GameState };
    engineAny.gameState = {
      ...engineAny.gameState,
      players: engineAny.gameState.players.map((p) =>
        p.playerNumber === 1
          ? { ...p, id: 'alice-id', username: 'Alice' }
          : { ...p, id: 'bob-id', username: 'Bob' }
      ),
    };

    await engine.handleHumanCellClick({ x: 3, y: 4 });
    await engine.handleHumanCellClick({ x: 3, y: 2 });
    await engine.handleHumanCellClick({ x: 5, y: 5 });

    const finalState = engine.getGameState();
    let storedSnapshots: GameState[] = [];
    const updateGameState = jest.fn();
    const hooks: HistoryManagerHooks = {
      getGameState: () => finalState,
      updateGameState,
      getStateSnapshots: () => storedSnapshots,
      setStateSnapshots: (snaps) => {
        storedSnapshots = snaps;
      },
      getInitialStateSnapshot: () => null,
      setInitialStateSnapshot: () => {},
    };

    rebuildSnapshotsFromMoveHistory(hooks, finalState);

    expect(updateGameState).not.toHaveBeenCalled();
    expect(storedSnapshots).toHaveLength(finalState.moveHistory.length);
    for (const snap of storedSnapshots) {
      expect(identitiesBySeat(snap)).toEqual(EXPECTED_PRE_SWAP);
    }
  });
});
