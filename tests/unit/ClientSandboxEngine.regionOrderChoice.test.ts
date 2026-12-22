import {
  ClientSandboxEngine,
  SandboxConfig,
  SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import {
  BoardType,
  GameState,
  PlayerChoice,
  PlayerChoiceResponseFor,
  Position,
  Territory,
  RegionOrderChoice,
  positionToString,
} from '../../src/shared/types/game';
import * as sandboxTerritory from '../../src/client/sandbox/sandboxTerritory';

/**
 * Sandbox RegionOrderChoice integration test.
 *
 * Mirrors GameEngine.regionOrderChoiceIntegration.test.ts but exercises
 * ClientSandboxEngine + SandboxInteractionHandler instead of the
 * server-side GameEngine + WebSocketInteractionHandler.
 *
 * Rules / docs anchors:
 * - RULES_SCENARIO_MATRIX.md – "Region order PlayerChoice" row in the territory section
 * - FAQ Q23 (self-elimination prerequisite and multi-region territory processing)
 */

describe('ClientSandboxEngine region order choice integration', () => {
  const boardType: BoardType = 'square8';

  function createEngineWithChoiceHandler(): {
    engine: ClientSandboxEngine;
    handler: SandboxInteractionHandler;
  } {
    const config: SandboxConfig = {
      boardType,
      numPlayers: 2,
      playerKinds: ['human', 'human'],
    };

    const handler: SandboxInteractionHandler = {
      async requestChoice<TChoice extends PlayerChoice>(
        choice: TChoice
      ): Promise<PlayerChoiceResponseFor<TChoice>> {
        // For RegionOrderChoice, deliberately select the SECOND option
        // to verify that the sandbox engine processes the chosen
        // region first.
        if (choice.type === 'region_order') {
          const regionChoice = choice as RegionOrderChoice;
          const options = regionChoice.options;
          const selectedOption = options[1] ?? options[0];

          return {
            choiceId: regionChoice.id,
            playerNumber: regionChoice.playerNumber,
            choiceType: regionChoice.type,
            selectedOption,
          } as PlayerChoiceResponseFor<TChoice>;
        }

        // For all other choices (e.g. capture_direction), just pick the
        // first option if present.
        const anyChoice = choice as any;
        const optionsArray: any[] = (anyChoice.options as any[]) ?? [];
        const selectedOption = optionsArray.length > 0 ? optionsArray[0] : undefined;

        return {
          choiceId: anyChoice.id,
          playerNumber: anyChoice.playerNumber,
          choiceType: anyChoice.type,
          selectedOption,
        } as PlayerChoiceResponseFor<TChoice>;
      },
    };

    const engine = new ClientSandboxEngine({ config, interactionHandler: handler });
    return { engine, handler };
  }

  test('processDisconnectedRegionsForCurrentPlayer honors RegionOrderChoice selection', async () => {
    const { engine } = createEngineWithChoiceHandler();
    const engineAny: any = engine;
    const state: GameState = engineAny.gameState as GameState;

    state.currentPlayer = 1;

    // Two synthetic disconnected regions with distinct positions so we
    // can distinguish them easily.
    const regionA: Territory = {
      spaces: [
        { x: 1, y: 1 },
        { x: 1, y: 2 },
      ],
      controllingPlayer: 0,
      isDisconnected: true,
    };

    const regionB: Territory = {
      spaces: [
        { x: 5, y: 5 },
        { x: 5, y: 6 },
      ],
      controllingPlayer: 0,
      isDisconnected: true,
    };

    // The shared territory decision helper re-checks the self-elimination
    // prerequisite when applying a region, so player 1 needs a stack outside
    // both regions (and player 2 needs one too, so the sandbox's
    // sole-player short-circuit does not skip territory processing).
    state.board.stacks.set('7,0', {
      position: { x: 7, y: 0 },
      rings: [1, 1],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 1,
    });
    state.board.stacks.set('7,7', {
      position: { x: 7, y: 7 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });

    const findRegionsSpy = jest
      .spyOn(sandboxTerritory, 'findDisconnectedRegionsOnBoard')
      .mockImplementationOnce(() => [regionA, regionB])
      .mockImplementation(() => []);

    // For this integration test we focus purely on ordering, so stub
    // the self-elimination prerequisite to always return true.
    jest.spyOn(engineAny, 'canProcessDisconnectedRegion').mockReturnValue(true);

    await engineAny.processDisconnectedRegionsForCurrentPlayer();

    expect(findRegionsSpy).toHaveBeenCalled();

    // The orchestrator-era sandbox applies a region through the shared
    // territory decision helper (collapsing its spaces), not through
    // sandboxTerritory.processDisconnectedRegionOnBoard. The first (and, since
    // the second region search is stubbed empty, only) region processed must
    // be regionB, because our handler selected the second option in the
    // RegionOrderChoice: its spaces are collapsed and regionA's are not.
    const collapsed = engineAny.gameState.board.collapsedSpaces as Map<string, number>;
    for (const p of regionB.spaces) {
      expect(collapsed.has(positionToString(p))).toBe(true);
    }
    for (const p of regionA.spaces) {
      expect(collapsed.has(positionToString(p))).toBe(false);
    }
  });
});
