/**
 * Safety & correctness regression tests for statePersistence.
 */

import {
  exportScenarioToFile,
  importScenarioFromFile,
  saveCurrentGameState,
} from '../../../src/client/sandbox/statePersistence';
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
