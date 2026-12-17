import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadVectorScenarios } from '../../../src/client/sandbox/scenarioLoader';
import { scenarioPositionError } from '../../../src/client/sandbox/scenarioValidation';

test('every test position offered from the Vite vector bundles opens with a legal sandbox action', async () => {
  const original = globalThis.fetch;
  const loaded: string[] = [];
  const handler: SandboxInteractionHandler = {
    async requestChoice() {
      throw new Error('unexpected choice on load');
    },
  };
  try {
    globalThis.fetch = jest.fn(async (url: string) => {
      expect(url).toMatch(/^\/scenarios\/vectors\/[a-z_]+\.vectors\.json$/);
      const name = url.split('/').pop()!;
      const bundle = JSON.parse(
        readFileSync(resolve(__dirname, '../../fixtures/contract-vectors/v2', name), 'utf8')
      );
      loaded.push(name);
      return { ok: true, json: async () => bundle };
    }) as unknown as typeof fetch;
    const scenarios = await loadVectorScenarios();
    expect(new Set(loaded).size).toBe(7);
    expect(scenarios).toHaveLength(44);
    const problems: string[] = [];
    for (const { id, state, boardType, playerCount } of scenarios) {
      const error = scenarioPositionError(state, boardType, playerCount);
      if (error) {
        problems.push(id + ' ' + error);
        continue;
      }
      const playerKinds = Array<'human'>(playerCount).fill('human');
      const engine = new ClientSandboxEngine({
        config: { boardType, numPlayers: playerCount, playerKinds },
        interactionHandler: handler,
        traceMode: false,
      });
      engine.initFromSerializedState(state, playerKinds, handler);
      const current = engine.getGameState();
      if (current.gameStatus !== 'active' || !engine.getValidMoves(current.currentPlayer).length)
        problems.push(id + ' no action');
    }
    expect(problems).toEqual([]);
  } finally {
    globalThis.fetch = original;
  }
});
