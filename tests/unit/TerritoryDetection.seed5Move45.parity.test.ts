import {
  BoardType,
  GameState,
  Move,
  Territory,
  positionToString,
} from '../../src/shared/types/game';
import { hashGameState } from '../../src/shared/engine/core';
import { runSandboxAITrace } from '../utils/traces';
import { BoardManager } from '../../src/server/game/BoardManager';
import {
  ClientSandboxEngine,
  SandboxConfig,
  SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import { findDisconnectedRegions as findDisconnectedRegionsShared } from '../../src/shared/engine/territoryDetection';
import { findDisconnectedRegionsOnBoard as findDisconnectedRegionsSandbox } from '../../src/client/sandbox/sandboxTerritory';

// Previously skipped whenever ORCHESTRATOR_ADAPTER_ENABLED was true (it always is: src/server/config/env.ts); re-enabled because it passes on the orchestrator path.

describe('Territory detection parity at seed 5 territory decision step', () => {
  const boardType: BoardType = 'square8';
  const numPlayers = 2;
  const seed = 5;
  const MAX_STEPS = 60;

  function createSandboxEngineFromInitial(initial: GameState): ClientSandboxEngine {
    const config: SandboxConfig = {
      boardType: initial.boardType,
      numPlayers: initial.players.length,
      playerKinds: initial.players
        .slice()
        .sort((a, b) => a.playerNumber - b.playerNumber)
        .map((p) => p.type as 'human' | 'ai'),
    };

    const handler: SandboxInteractionHandler = {
      async requestChoice(choice: any) {
        const options = ((choice as any).options as any[]) ?? [];
        const selectedOption = options.length > 0 ? options[0] : undefined;

        return {
          choiceId: (choice as any).id,
          playerNumber: (choice as any).playerNumber,
          choiceType: (choice as any).type,
          selectedOption,
        } as any;
      },
    };

    const engine = new ClientSandboxEngine({
      config,
      interactionHandler: handler,
      traceMode: true,
    });
    const engineAny: any = engine;
    engineAny.gameState = initial;
    return engine;
  }

  test('shared vs backend vs sandbox detectors at first territory decision', async () => {
    const trace = await runSandboxAITrace(boardType, numPlayers, seed, MAX_STEPS);
    expect(trace.entries.length).toBeGreaterThan(0);

    const targetIndex = trace.entries.findIndex(
      (e) =>
        e.action.type === 'choose_territory_option' || e.action.type === 'process_territory_region'
    );
    expect(targetIndex).toBeGreaterThanOrEqual(0);

    const engine = createSandboxEngineFromInitial(trace.initialState);
    for (let i = 0; i < targetIndex; i++) {
      const move = trace.entries[i].action as Move;
      await engine.applyCanonicalMove(move);
    }

    const stateBefore = engine.getGameState();

    // applyCanonicalMove can return silently, so prove the replay reached the
    // exact decision under test and not an earlier or drifted position.
    const targetEntry = trace.entries[targetIndex];
    expect(stateBefore.currentPhase).toBe(targetEntry.phaseBefore);
    expect(stateBefore.currentPlayer).toBe(targetEntry.actor);
    expect(targetEntry.stateHashBefore).toBeDefined();
    expect(hashGameState(stateBefore)).toBe(targetEntry.stateHashBefore);

    const movingPlayer = stateBefore.currentPlayer;

    const normalize = (regions: Territory[]) =>
      regions
        .map((region) => ({
          controllingPlayer: region.controllingPlayer,
          isDisconnected: region.isDisconnected,
          spaces: region.spaces.map(positionToString).sort(),
        }))
        .sort((a, b) => (a.spaces[0] < b.spaces[0] ? -1 : a.spaces[0] > b.spaces[0] ? 1 : 0));

    const shared = normalize(findDisconnectedRegionsShared(stateBefore.board, movingPlayer));
    const sandbox = normalize(findDisconnectedRegionsSandbox(stateBefore.board, movingPlayer));
    const boardManager = new BoardManager(stateBefore.boardType);
    const backend = normalize(
      boardManager.findDisconnectedRegions(stateBefore.board, movingPlayer)
    );

    expect(shared.length).toBeGreaterThan(0);
    expect(sandbox).toEqual(shared);
    expect(backend).toEqual(shared);
  });
});
