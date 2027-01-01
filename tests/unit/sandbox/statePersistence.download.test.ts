import {
  exportDamagedScenarioList,
  exportGameStateToFile,
  exportScenarioToFile,
  importScenarioFromFile,
  readScenarioPreview,
  importAndSaveScenarioFromFile,
  saveCurrentGameState,
} from '../../../src/client/sandbox/statePersistence';
import { getSerializedState } from '../../../src/client/sandbox/sandboxStateManager';
import {
  CUSTOM_SCENARIOS_STORAGE_KEY,
  MAX_CUSTOM_SCENARIOS,
} from '../../../src/client/sandbox/scenarioTypes';
import { createTestGameState } from '../../utils/fixtures';
import { games, toRecord } from '../../utils/differentialRecords';
import { reconstructStateAtMove } from '../../../src/shared/engine/replayHelpers';
import {
  deserializeGameState,
  serializeGameState,
} from '../../../src/shared/engine/contracts/serialization';
import { prepareRecordedPlayback } from '../../../src/client/sandbox/recordedPlayback';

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

  it('downloads damaged text verbatim as a plain file, never as a playable position', async () => {
    const raw = '  [{"name":"Rings ⚪"},\n  {"id": ';
    exportDamagedScenarioList(raw);
    expect(download).toHaveBeenCalledWith('ringrift_damaged_scenarios.txt');
    const blob = createURL.mock.calls[0][0];
    expect(blob.type).toBe('text/plain');
    const text = await new Promise<string>((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(reader.error);
      reader.readAsText(blob);
    });
    expect(text).toBe(raw);
    expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:scenario');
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

  it.each([
    ['Best of two', 'best_of_2'],
    ['Player 2', undefined],
  ])('remembers whether the computer was the practice opponent (%s)', async (name, practice) => {
    const against = createTestGameState({ currentPlayer: 1 });
    against.players[1] = { ...against.players[1], type: 'ai', username: name };
    const saved = saveCurrentGameState(against, { name: 'Lesson' });
    expect(saved.practice).toBe(practice);
    const file = { text: async () => JSON.stringify(saved) } as File;
    const loaded = await importScenarioFromFile(file);
    expect(loaded.practice).toBe(practice);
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

  describe('the opening position of a game', () => {
    const opening = getSerializedState({ ...game, moveHistory: [] });
    const file = (data: unknown) => ({ text: async () => JSON.stringify(data) }) as File;

    it('matches revisions without reusing device IDs or grouping anonymous fixtures', async () => {
      const saved = saveCurrentGameState(game, { name: 'Original', opening });
      const before = localStorage.getItem(key);
      const clock = jest.spyOn(Date, 'now').mockReturnValue(100);
      const first = await readScenarioPreview(file(saved));
      clock.mockReturnValue(101);
      const next = await readScenarioPreview(file({ ...saved, name: 'Revision' }));
      expect(next.sourceId).toBeDefined();
      expect(next.sourceId).toEqual(first.sourceId);
      expect(next.scenario.id).not.toBe(first.scenario.id);
      expect(next.scenario.id).not.toBe(saved.id);
      expect(next.scenario).not.toHaveProperty('sourceId');
      const fixture = { kind: 'ringrift_sandbox_fixture_v1', boardType: 'square8' };
      expect((await readScenarioPreview(file(fixture))).sourceId).toBeUndefined();
      const named = await readScenarioPreview(file({ ...fixture, id: saved.id }));
      expect(named.sourceId).toBeDefined();
      expect(named.sourceId).not.toEqual(first.sourceId);
      expect(localStorage.getItem(key)).toBe(before);
    });

    it('is saved, and survives an import', async () => {
      const saved = saveCurrentGameState(game, { name: 'Custom', opening });
      expect(JSON.parse(localStorage.getItem(key) ?? 'null')[0].opening).toEqual(
        JSON.parse(JSON.stringify(opening))
      );
      const loaded = await importScenarioFromFile(file(saved));
      expect(loaded.opening).toEqual(JSON.parse(JSON.stringify(opening)));
    });

    it('is not needed to import an older file', async () => {
      const saved = saveCurrentGameState(game, { name: 'Older' });
      expect(saved).not.toHaveProperty('opening');
      expect(await importScenarioFromFile(file(saved))).not.toHaveProperty('opening');
    });

    it.each([
      ['cannot be read', { players: [] }],
      [
        'has moves of its own',
        {
          moveHistory: [
            {
              id: 'm1',
              type: 'place_ring',
              player: 1,
              to: { x: 0, y: 0 },
              moveNumber: 1,
              thinkTime: 0,
              timestamp: '2026-01-01T00:00:00Z',
            },
          ],
        },
      ],
    ])('is left out if it %s, and the saved position still opens', async (_reason, damage) => {
      const saved = saveCurrentGameState(game, { name: 'Damaged' });
      const loaded = await importScenarioFromFile(
        file({ ...saved, opening: { ...opening, ...damage } })
      );
      expect(loaded).not.toHaveProperty('opening');
      expect(loaded.state).toEqual(JSON.parse(JSON.stringify(saved.state)));
    });
  });

  describe('fixture round trip', () => {
    const file = (data: unknown) => ({ text: async () => JSON.stringify(data) }) as File;
    const fromDownload = async () => {
      const text = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(reader.error);
        reader.readAsText(createURL.mock.calls[0][0]);
      });
      return importScenarioFromFile({ text: async () => text } as File);
    };

    it.each(['save', 'direct'])(
      'keeps the local seat choice through a %s download',
      async (path) => {
        if (path === 'save') {
          const saved = saveCurrentGameState(game, { name: 'Two friends' });
          expect(saved.keepSeats).toBe(true);
          exportScenarioToFile(saved);
        } else {
          exportGameStateToFile(game, 'Two friends');
        }
        const before = localStorage.getItem(key);
        const loaded = await fromDownload();
        expect(loaded.keepSeats).toBe(true);
        expect(loaded.state).toEqual(JSON.parse(JSON.stringify(getSerializedState(game))));
        expect(localStorage.getItem(key)).toBe(before);
      }
    );

    it('leaves the seat choice unset for a computer opponent and larger games', async () => {
      const versusAI = createTestGameState({ currentPlayer: 1 });
      versusAI.players[1].type = 'ai';
      const saved = saveCurrentGameState(versusAI, { name: 'Computer' });
      expect(saved.keepSeats).toBeUndefined();
      exportGameStateToFile(versusAI, 'Computer');
      expect((await fromDownload()).keepSeats).toBeUndefined();
      const three = saveCurrentGameState(createTestGameState({ currentPlayer: 1, numPlayers: 3 }), {
        name: 'Three',
      });
      expect(three.keepSeats).toBeUndefined();
      expect(
        (await importScenarioFromFile(file({ ...three, keepSeats: true }))).keepSeats
      ).toBeUndefined();
    });

    it('never takes a seat list or a truthy substitute for the setup flag from a file', async () => {
      const saved = saveCurrentGameState(game, { name: 'Plain' });
      for (const keepSeats of [undefined, false, 1, 'true', ['human', 'ai']]) {
        const loaded = await importScenarioFromFile(
          file({ ...saved, keepSeats, playerTypes: ['ai', 'ai'] })
        );
        expect(loaded).not.toHaveProperty('keepSeats');
        expect(loaded).not.toHaveProperty('playerTypes');
      }
      const recording = await importScenarioFromFile(
        file({
          ...saved,
          keepSeats: true,
          selfPlayMeta: { dbPath: 'sandbox_fixture', gameId: 'fixture', totalMoves: 0 },
        })
      );
      expect(recording.keepSeats).toBeUndefined();
    });

    it.each(['square8', 'hex8'] as const)(
      'reopens every exported %s playback frame',
      async (boardType) => {
        const record = games.find((g) => g.players === 2 && g.board === boardType);
        if (!record) throw new Error('Missing synthetic recording');
        const moveHistory = record.moves
          .slice(0, 4)
          .map(({ moveNumber, ...move }, i) => (i % 2 ? { ...move, moveNumber } : move));
        const before = await importScenarioFromFile(
          file({
            kind: 'ringrift_sandbox_fixture_v1',
            boardType,
            moveHistory,
            rngSeed: 0,
          })
        );
        const first = prepareRecordedPlayback(before);
        expect(first?.snapshots).toHaveLength(4);
        exportScenarioToFile(before);
        const after = await fromDownload();
        expect(after.selfPlayMeta).toEqual(before.selfPlayMeta);
        expect(after.state.rngSeed).toBe(0);
        const second = prepareRecordedPlayback(after);
        expect(second?.snapshots.map((state) => getSerializedState(state))).toEqual(
          first?.snapshots.map((state) => getSerializedState(state))
        );
        expect(localStorage.getItem(key)).toBeNull();
      }
    );

    it.each([
      ['square8', 0],
      ['square8', 2],
      ['hex8', 0],
      ['hex8', 2],
    ] as const)(
      'reopens a %s snapshot even with %i outer debug moves',
      async (boardType, count) => {
        const record = games.find((g) => g.players === 2 && g.board === boardType);
        if (!record) throw new Error('Missing synthetic recording');
        const fixture = { kind: 'ringrift_sandbox_fixture_v1', boardType };
        const start = await importScenarioFromFile(
          file({ ...fixture, moveHistory: record.moves.slice(0, 1) })
        );
        const playback = prepareRecordedPlayback(start);
        if (!playback) throw new Error('Missing fixture prefix');
        const state = getSerializedState(playback.final);
        expect(state.moveHistory).toHaveLength(1);

        const snapshot = await importScenarioFromFile(
          file({ ...fixture, state, moveHistory: record.moves.slice(0, count) })
        );
        exportScenarioToFile(snapshot);
        const loaded = await fromDownload();
        expect(snapshot.selfPlayMeta?.totalMoves).toBe(1);
        expect(snapshot.selfPlayMeta).not.toHaveProperty('moves');
        expect(loaded.selfPlayMeta).toEqual(snapshot.selfPlayMeta);
        expect(loaded.state).toEqual(snapshot.state);
        expect(prepareRecordedPlayback(loaded)).toBeUndefined();
        expect(localStorage.getItem(key)).toBeNull();
      }
    );

    describe.each(['fixture', 'scenario'])('%s turn evidence', (format) => {
      const record = games.find((g) => g.players === 2 && g.board === 'square8');
      if (!record) throw new Error('Missing synthetic recording');
      const legacy = toRecord(record);
      const explicit = serializeGameState(
        reconstructStateAtMove(
          { ...legacy, rulesOptions: { ...legacy.rulesOptions, turnProtocol: 'explicit-v2' } },
          1
        )
      );
      const asFile = (state: typeof explicit) =>
        file(
          format === 'fixture'
            ? { kind: 'ringrift_sandbox_fixture_v1', state }
            : { id: 'turn', name: 'Turn', boardType: 'square8', state }
        );

      it.each(['missing', 'malformed', 'unversioned'])(
        'refuses %s evidence before writing to storage',
        async (problem) => {
          const state = { ...explicit };
          if (problem === 'missing') delete state.turnEvidence;
          if (problem === 'malformed') state.turnEvidence = [[3, 3, 3, 0, -1, -1]];
          if (problem === 'unversioned') delete state.rulesOptions;
          expect(() => deserializeGameState(state)).toThrow('Invalid turn evidence');
          const write = jest.spyOn(Storage.prototype, 'setItem');
          await expect(importAndSaveScenarioFromFile(asFile(state))).rejects.toThrow(
            /turn evidence/i
          );
          expect(write).not.toHaveBeenCalled();
        }
      );

      it('preserves readable explicit and legacy positions', async () => {
        for (const state of [explicit, serializeGameState(reconstructStateAtMove(legacy, 1))]) {
          const loaded = await importScenarioFromFile(asFile(state));
          expect(loaded.state).toEqual(JSON.parse(JSON.stringify(state)));
          expect(() => deserializeGameState(loaded.state)).not.toThrow();
        }
      });
    });

    it('keeps snapshots distinct from an ordinary position and never applies their prefix twice', async () => {
      const start = await importScenarioFromFile(
        file({
          kind: 'ringrift_sandbox_fixture_v1',
          boardType: 'square8',
          moveHistory: [{ type: 'place_ring', player: 1, to: { x: 0, y: 0 }, placementCount: 1 }],
        })
      );
      const playback = prepareRecordedPlayback(start);
      if (!playback) throw new Error('Missing fixture prefix');
      const state = getSerializedState(playback.final);
      const snapshot = await importScenarioFromFile(
        file({
          kind: 'ringrift_sandbox_fixture_v1',
          boardType: 'square8',
          state,
        })
      );
      exportScenarioToFile(snapshot);
      const loaded = await fromDownload();
      expect(loaded.selfPlayMeta).toEqual(snapshot.selfPlayMeta);
      expect(prepareRecordedPlayback(loaded)).toBeUndefined();
      const { selfPlayMeta: _meta, ...ordinary } = snapshot;
      const position = await importScenarioFromFile(file(ordinary));
      expect(position.selfPlayMeta).toBeUndefined();
      expect(position.state).toEqual(snapshot.state);
      expect(prepareRecordedPlayback(position)).toBeUndefined();
    });

    it.each([
      null,
      'invalid',
      { gameId: '' },
      { moves: false },
      { moves: undefined },
      { moves: [null] },
      { totalMoves: 0 },
      { gameId: [] },
      { moves: [{ type: 'skip_placement', player: 3 }] },
      { rows: [] },
      { dbPath: 'other.db' },
      { completed: true },
      { winner: 1 },
    ])('rejects broken or foreign fixture metadata before saving (#%#)', async (patch) => {
      const before = await importScenarioFromFile(
        file({
          kind: 'ringrift_sandbox_fixture_v1',
          boardType: 'square8',
          moveHistory: [{ type: 'place_ring', player: 1, to: { x: 0, y: 0 } }],
        })
      );
      const selfPlayMeta =
        typeof patch === 'object' && patch !== null ? { ...before.selfPlayMeta, ...patch } : patch;
      await expect(
        importAndSaveScenarioFromFile(file({ ...before, selfPlayMeta }))
      ).rejects.toThrow(/Invalid scenario file/);
      expect(localStorage.getItem(key)).toBeNull();
    });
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
