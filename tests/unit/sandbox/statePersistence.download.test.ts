import {
  exportGameStateToFile,
  saveCurrentGameState,
} from '../../../src/client/sandbox/statePersistence';
import { getSerializedState } from '../../../src/client/sandbox/sandboxStateManager';
import {
  CUSTOM_SCENARIOS_STORAGE_KEY,
  MAX_CUSTOM_SCENARIOS,
} from '../../../src/client/sandbox/scenarioTypes';
import { createTestGameState } from '../../utils/fixtures';

describe('file-only scenario export', () => {
  const game = createTestGameState({ currentPlayer: 1, rngSeed: 123 });
  const key = CUSTOM_SCENARIOS_STORAGE_KEY;
  const createURL = jest.fn((_blob: Blob) => 'blob:scenario');
  const oldCreate = URL.createObjectURL;
  const oldRevoke = URL.revokeObjectURL;
  const download = jest.fn();

  beforeEach(() => {
    URL.createObjectURL = createURL;
    URL.revokeObjectURL = jest.fn();
    jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
      this: HTMLAnchorElement
    ) {
      download(this.download);
    });
  });

  afterEach(() => {
    jest.restoreAllMocks();
    URL.createObjectURL = oldCreate;
    URL.revokeObjectURL = oldRevoke;
    localStorage.removeItem(key);
  });

  it('downloads when local saves cannot be written', () => {
    const write = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new Error('Quota exceeded');
    });
    exportGameStateToFile(game, 'My backup');
    expect(download).toHaveBeenCalledWith('ringrift_scenario_my_backup.json');
    expect(download).toHaveBeenCalledTimes(1);
    expect(write).not.toHaveBeenCalled();
  });

  it('keeps every saved position when the list is full', () => {
    for (let i = 0; i < MAX_CUSTOM_SCENARIOS; i++)
      saveCurrentGameState(game, { name: `Saved ${i}` });
    const before = localStorage.getItem(key);
    expect(JSON.parse(before ?? 'null')).toHaveLength(MAX_CUSTOM_SCENARIOS);
    const write = jest.spyOn(Storage.prototype, 'setItem');
    exportGameStateToFile(game, 'Diagnostic');
    expect(write).not.toHaveBeenCalled();
    expect(localStorage.getItem(key)).toBe(before);
  });

  it('keeps the saved scenario format, including the seed, without making a local copy', async () => {
    exportGameStateToFile(game, 'Diagnostic');
    const text = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(reader.error);
      reader.readAsText(createURL.mock.calls[0][0]);
    });
    expect(JSON.parse(text)).toMatchObject({
      id: expect.stringMatching(/^custom_/),
      name: 'Diagnostic',
      boardType: game.boardType,
      playerCount: game.players.length,
      source: 'custom',
      category: 'placement',
      tags: ['saved', 'ring_placement'],
      createdAt: expect.any(String),
      state: JSON.parse(JSON.stringify(getSerializedState(game))),
    });
    expect(localStorage.getItem(key)).toBeNull();
  });

  it('still writes an explicit save and propagates a failure to save', () => {
    const saved = saveCurrentGameState(game, { name: 'Keep' });
    const before = localStorage.getItem(key);
    expect(JSON.parse(before ?? 'null')).toEqual([JSON.parse(JSON.stringify(saved))]);
    jest.spyOn(console, 'error').mockImplementation(() => {});
    jest.spyOn(Storage.prototype, 'setItem').mockImplementationOnce(() => {
      throw new Error('Storage full');
    });
    expect(() => saveCurrentGameState(game, { name: 'Another' })).toThrow(/failed to save/i);
    expect(localStorage.getItem(key)).toBe(before);
    expect(download).not.toHaveBeenCalled();
  });
});
