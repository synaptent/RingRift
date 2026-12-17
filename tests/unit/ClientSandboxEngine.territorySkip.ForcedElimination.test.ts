import { addCornerClaim } from '../helpers/territoryChoices';
import type { Move } from '../../src/shared/types/game';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import { createSquare19TwoRegionTerritoryScenario } from '../helpers/squareTerritoryScenario';

// Optional parity-style regression:
// Ensure the sandbox adapter (which wraps the shared orchestrator) observes the
// same territory_processing → forced_elimination transition for
// skip_territory_processing.

describe('ClientSandboxEngine territorySkip → ForcedElimination parity regression', () => {
  it.each([true, false])(
    'keeps forced elimination explicit after skipping territory (trace mode %s)',
    async (traceMode) => {
      const { initialState } = createSquare19TwoRegionTerritoryScenario(
        'sandbox-regression-territory-skip-to-forced-elimination'
      );

      addCornerClaim(initialState, false);
      const state = {
        ...initialState,
        moveHistory: [],
        history: [],
        currentPlayer: 1,
        currentPhase: 'territory_processing',
        gameStatus: 'active',
        players: initialState.players.map((p) =>
          p.playerNumber === 1 ? { ...p, eliminatedRings: initialState.victoryThreshold } : p
        ),
      };

      const prompts: string[] = [];
      let chosen;
      const interactionHandler = {
        requestChoice: async (choice: any) => {
          prompts.push(choice.eliminationContext);
          const option = choice.options[choice.options.length - 1];
          chosen = option.stackPosition;
          return {
            choiceType: choice.type,
            choiceId: choice.id,
            playerNumber: 1,
            selectedOption: option,
          };
        },
      } as any;

      const engine = new ClientSandboxEngine({
        config: {
          boardType: 'square19',
          numPlayers: 2,
          playerKinds: ['human', 'human'],
        },
        interactionHandler,
        traceMode,
      });

      engine.initFromSerializedState(
        serializeGameState(state as any),
        ['human', 'human'],
        interactionHandler
      );

      // Intentionally reach into the adapter for a pure "what would happen" check.
      // This avoids auto-resolving decisions during processMove().
      const adapter = (engine as any).getOrchestratorAdapter();

      const skipMove: Move = {
        id: 'skip-territory-1',
        type: 'skip_territory_processing',
        player: 1,
        to: { x: 0, y: 0 },
        timestamp: new Date(0),
        thinkTime: 0,
        moveNumber: 1,
      } as Move;

      const preview = adapter.previewMove(skipMove);

      expect(preview.valid).toBe(true);
      expect(preview.nextState.gameStatus).toBe('active');
      expect(preview.nextState.currentPhase).toBe('forced_elimination');
      const result = await adapter.processMove(skipMove);
      expect(result.success).toBe(true);
      const after = engine.getGameState();
      if (traceMode) {
        expect(prompts).toEqual([]);
        expect(after.currentPhase).toBe('forced_elimination');
        expect(after.moveHistory.map((m) => m.type)).toEqual(['skip_territory_processing']);
        return;
      }
      expect(prompts).toEqual(['forced']);
      expect(after.moveHistory.map((m) => m.type)).toEqual([
        'skip_territory_processing',
        'forced_elimination',
      ]);
      expect(after.moveHistory[1].to).toEqual(chosen);
      expect(after.moveHistory.map((m) => m.moveNumber)).toEqual([1, 2]);
      expect(after.history).toHaveLength(2);
    }
  );
});
