/**
 * Tests for statePersistence utilities.
 */

import {
  buildTestFixtureFromGameState,
  saveCurrentGameState,
  exportScenarioToFile,
  importAndSaveScenarioFromFile,
  importScenarioFromFile,
} from '../../../src/client/sandbox/statePersistence';
import type { GameState } from '../../../src/shared/types/game';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';
import * as scenarioLoader from '../../../src/client/sandbox/scenarioLoader';
import * as serialization from '../../../src/shared/engine/contracts/serialization';
import { createTestGameState } from '../../utils/fixtures';

// Mock dependencies
jest.mock('../../../src/client/sandbox/scenarioLoader', () => ({
  saveCustomScenario: jest.fn(),
}));

jest.mock('../../../src/shared/engine/contracts/serialization', () => ({
  serializeGameState: jest.fn((state) => state),
}));

const mockSaveCustomScenario = scenarioLoader.saveCustomScenario as jest.Mock;
const mockSerializeGameState = serialization.serializeGameState as jest.Mock;

describe('statePersistence', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('saveCurrentGameState', () => {
    const createMockGameState = (overrides: Partial<GameState> = {}): GameState =>
      ({
        id: 'test-game',
        boardType: 'square8',
        currentPhase: 'ring_placement',
        currentPlayer: 1,
        gameStatus: 'active',
        players: [{ id: 1 }, { id: 2 }],
        board: {
          cells: [],
          boardType: 'square8',
        },
        moveHistory: [],
        ...overrides,
      }) as GameState;

    it('should create scenario with provided name', () => {
      const gameState = createMockGameState();
      const scenario = saveCurrentGameState(gameState, { name: 'My Test Save' });

      expect(scenario.name).toBe('My Test Save');
    });

    it('should create scenario with provided description', () => {
      const gameState = createMockGameState();
      const scenario = saveCurrentGameState(gameState, {
        name: 'Test',
        description: 'Custom description',
      });

      expect(scenario.description).toBe('Custom description');
    });

    it('should generate default description when not provided', () => {
      const gameState = createMockGameState({ moveHistory: [{}, {}, {}] as any[] });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.description).toContain('turn 4');
      expect(scenario.description).toContain('ring_placement');
    });

    it('should infer category from phase - ring_placement', () => {
      const gameState = createMockGameState({ currentPhase: 'ring_placement' });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.category).toBe('placement');
    });

    it('should infer category from phase - movement', () => {
      const gameState = createMockGameState({ currentPhase: 'movement' });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.category).toBe('movement');
    });

    it('should infer category from phase - chain_capture', () => {
      const gameState = createMockGameState({ currentPhase: 'chain_capture' });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.category).toBe('chain_capture');
    });

    it('should infer category from phase - process_line', () => {
      const gameState = createMockGameState({ currentPhase: 'process_line' });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.category).toBe('line_processing');
    });

    it('should infer category from phase - choose_line_option', () => {
      const gameState = createMockGameState({ currentPhase: 'choose_line_option' });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.category).toBe('line_processing');
    });

    it('should infer category from phase - choose_territory_option', () => {
      const gameState = createMockGameState({ currentPhase: 'choose_territory_option' });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.category).toBe('territory_processing');
    });

    it('should use custom category when unknown phase', () => {
      const gameState = createMockGameState({ currentPhase: 'unknown_phase' as any });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.category).toBe('custom');
    });

    it('should use provided category override', () => {
      const gameState = createMockGameState();
      const scenario = saveCurrentGameState(gameState, {
        name: 'Test',
        category: 'capture',
      });

      expect(scenario.category).toBe('capture');
    });

    it('should generate unique ID', () => {
      const gameState = createMockGameState();
      const scenario1 = saveCurrentGameState(gameState, { name: 'Test 1' });
      const scenario2 = saveCurrentGameState(gameState, { name: 'Test 2' });

      expect(scenario1.id).not.toBe(scenario2.id);
      expect(scenario1.id).toMatch(/^custom_/);
    });

    it('should set correct boardType', () => {
      const gameState = createMockGameState({ boardType: 'hex11' });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.boardType).toBe('hex11');
    });

    it('should set correct playerCount', () => {
      const gameState = createMockGameState({
        players: [{ id: 1 }, { id: 2 }, { id: 3 }] as any[],
      });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.playerCount).toBe(3);
    });

    it('should set source as custom', () => {
      const gameState = createMockGameState();
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.source).toBe('custom');
    });

    it('should set createdAt timestamp', () => {
      const beforeTime = new Date().toISOString();
      const gameState = createMockGameState();
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });
      const afterTime = new Date().toISOString();

      expect(scenario.createdAt).toBeDefined();
      expect(scenario.createdAt! >= beforeTime).toBe(true);
      expect(scenario.createdAt! <= afterTime).toBe(true);
    });

    it('should call serializeGameState', () => {
      const gameState = createMockGameState();
      saveCurrentGameState(gameState, { name: 'Test' });

      expect(mockSerializeGameState).toHaveBeenCalledWith(gameState);
    });

    it('should call saveCustomScenario', () => {
      const gameState = createMockGameState();
      saveCurrentGameState(gameState, { name: 'Test' });

      expect(mockSaveCustomScenario).toHaveBeenCalled();
    });

    it('should include default tags', () => {
      const gameState = createMockGameState({ currentPhase: 'movement' });
      const scenario = saveCurrentGameState(gameState, { name: 'Test' });

      expect(scenario.tags).toContain('saved');
      expect(scenario.tags).toContain('movement');
    });

    it('should use provided tags', () => {
      const gameState = createMockGameState();
      const scenario = saveCurrentGameState(gameState, {
        name: 'Test',
        tags: ['custom-tag', 'another-tag'],
      });

      expect(scenario.tags).toEqual(['custom-tag', 'another-tag']);
    });
  });

  describe('exportScenarioToFile', () => {
    let mockCreateElement: jest.SpyInstance;
    let mockAppendChild: jest.SpyInstance;
    let mockRemoveChild: jest.SpyInstance;
    let mockAnchorClick: jest.Mock;
    let originalCreateObjectURL: typeof URL.createObjectURL;
    let originalRevokeObjectURL: typeof URL.revokeObjectURL;

    beforeEach(() => {
      mockAnchorClick = jest.fn();
      mockCreateElement = jest.spyOn(document, 'createElement').mockReturnValue({
        href: '',
        download: '',
        click: mockAnchorClick,
      } as unknown as HTMLAnchorElement);
      mockAppendChild = jest.spyOn(document.body, 'appendChild').mockImplementation();
      mockRemoveChild = jest.spyOn(document.body, 'removeChild').mockImplementation();

      // Mock URL methods globally since they don't exist in jsdom
      originalCreateObjectURL = URL.createObjectURL;
      originalRevokeObjectURL = URL.revokeObjectURL;
      URL.createObjectURL = jest.fn().mockReturnValue('blob:test-url');
      URL.revokeObjectURL = jest.fn();
    });

    afterEach(() => {
      mockCreateElement.mockRestore();
      mockAppendChild.mockRestore();
      mockRemoveChild.mockRestore();
      URL.createObjectURL = originalCreateObjectURL;
      URL.revokeObjectURL = originalRevokeObjectURL;
    });

    const createMockScenario = (): LoadableScenario => ({
      id: 'test-scenario',
      name: 'Test Scenario Name',
      description: 'Test description',
      category: 'custom',
      tags: [],
      boardType: 'square8',
      playerCount: 2,
      state: {} as any,
    });

    it('should create download link with correct filename', () => {
      const scenario = createMockScenario();
      exportScenarioToFile(scenario);

      const anchor = mockCreateElement.mock.results[0].value;
      expect(anchor.download).toBe('ringrift_scenario_test_scenario_name.json');
    });

    it('should sanitize filename - remove special characters', () => {
      const scenario = createMockScenario();
      scenario.name = 'Test!@#$%Name';
      exportScenarioToFile(scenario);

      const anchor = mockCreateElement.mock.results[0].value;
      expect(anchor.download).toBe('ringrift_scenario_test_name.json');
    });

    it('should create Blob with JSON content', () => {
      const scenario = createMockScenario();
      exportScenarioToFile(scenario);

      expect(URL.createObjectURL).toHaveBeenCalledWith(expect.any(Blob));
    });

    it('should trigger download click', () => {
      const scenario = createMockScenario();
      exportScenarioToFile(scenario);

      expect(mockAnchorClick).toHaveBeenCalled();
    });

    describe('interrupted scenario download', () => {
      it('releases the URL even if the page rejects the temporary link', () => {
        const error = new Error('Cannot insert link');
        mockAppendChild.mockImplementationOnce(() => {
          throw error;
        });
        expect(() => exportScenarioToFile(createMockScenario())).toThrow(error);
        expect(mockAnchorClick).not.toHaveBeenCalled();
        expect(mockRemoveChild).not.toHaveBeenCalled();
        expect(URL.revokeObjectURL).toHaveBeenCalledTimes(1);
        expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test-url');
      });

      it('removes the link and propagates a blocked click', () => {
        const error = new Error('Download blocked');
        mockAnchorClick.mockImplementationOnce(() => {
          throw error;
        });
        expect(() => exportScenarioToFile(createMockScenario())).toThrow(error);
        expect(mockRemoveChild).toHaveBeenCalledWith(mockCreateElement.mock.results[0].value);
        expect(URL.revokeObjectURL).toHaveBeenCalledTimes(1);
        expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test-url');
      });

      it('still releases the URL on a cleanup exception', () => {
        const error = new Error('Cannot detach link');
        mockRemoveChild.mockImplementationOnce(() => {
          throw error;
        });
        expect(() => exportScenarioToFile(createMockScenario())).toThrow(error);
        expect(URL.revokeObjectURL).toHaveBeenCalledTimes(1);
        expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test-url');
      });

      it('leaves no links, object URLs or new saved scenarios after two failures and a retry', () => {
        mockCreateElement.mockRestore();
        mockAppendChild.mockRestore();
        mockRemoveChild.mockRestore();
        const links: HTMLAnchorElement[] = [];
        const click = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(function (
          this: HTMLAnchorElement
        ) {
          links.push(this);
          if (links.length === 1) throw new Error('First');
          if (links.length === 2) throw new Error('Second');
        });
        URL.createObjectURL = jest
          .fn()
          .mockReturnValueOnce('blob:first')
          .mockReturnValueOnce('blob:second')
          .mockReturnValueOnce('blob:third');
        const scenario = createMockScenario();
        try {
          expect(() => exportScenarioToFile(scenario)).toThrow('First');
          expect(() => exportScenarioToFile(scenario)).toThrow('Second');
          exportScenarioToFile(scenario);
          expect(click).toHaveBeenCalledTimes(3);
          for (const anchor of links) expect(anchor.isConnected).toBe(false);
          expect(URL.createObjectURL).toHaveBeenCalledTimes(3);
          expect(URL.revokeObjectURL).toHaveBeenCalledTimes(3);
          for (const url of ['blob:first', 'blob:second', 'blob:third']) {
            expect(URL.revokeObjectURL).toHaveBeenCalledWith(url);
          }
          expect(mockSaveCustomScenario).not.toHaveBeenCalled();
        } finally {
          for (const anchor of links) anchor.remove();
          click.mockRestore();
        }
      });
    });

    it('should cleanup after download', () => {
      const scenario = createMockScenario();
      exportScenarioToFile(scenario);

      expect(mockRemoveChild).toHaveBeenCalled();
      expect(URL.revokeObjectURL).toHaveBeenCalledWith('blob:test-url');
    });
  });

  describe('importScenarioFromFile', () => {
    const createMockFile = (content: string): File => {
      const file = new File([content], 'test.json', { type: 'application/json' });
      // Mock text() method since it's not available in jsdom
      file.text = jest.fn().mockResolvedValue(content);
      return file;
    };

    const validScenarioData = {
      id: 'imported-1',
      name: 'Imported Scenario',
      description: 'Test import',
      category: 'custom',
      boardType: 'square8',
      state: {
        board: {
          type: 'square8',
          size: 8,
          stacks: {},
          markers: {},
          collapsedSpaces: {},
          eliminatedRings: {},
        },
        players: [1, 2].map((playerNumber) => ({
          playerNumber,
          ringsInHand: 18,
          eliminatedRings: 0,
          territorySpaces: 0,
        })),
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        gameStatus: 'active',
        moveHistory: [],
        turnNumber: 1,
        victoryThreshold: 18,
        territoryVictoryThreshold: 33,
      },
    };

    describe('fixture snapshot validation', () => {
      const fileFor = (fields: Record<string, unknown>) =>
        createMockFile(
          JSON.stringify({ kind: 'ringrift_sandbox_fixture_v1', boardType: 'square8', ...fields })
        );

      it.each([
        { players: { length: 5 } },
        { players: { length: { toString: null } } },
        { players: '12' },
        { players: 2 },
        { players: [validScenarioData.state.players[0]] },
        { players: [null, null] },
        {
          players: [1, 2, 3, 4, 5].map((playerNumber) => ({
            ...validScenarioData.state.players[0],
            playerNumber,
          })),
        },
      ])('rejects invalid players before using their length (#%#)', async ({ players }) => {
        const file = fileFor({ state: { ...validScenarioData.state, players } });
        await expect(importAndSaveScenarioFromFile(file)).rejects.toThrow('Invalid scenario file');
        expect(mockSaveCustomScenario).not.toHaveBeenCalled();
      });

      it.each([false, 0, '', 'snapshot', 1, null])(
        'rejects a supplied non-object state (%p)',
        async (state) => {
          await expect(importAndSaveScenarioFromFile(fileFor({ state }))).rejects.toThrow(
            'Invalid scenario file'
          );
          expect(mockSaveCustomScenario).not.toHaveBeenCalled();
        }
      );

      it('rejects a board type that only matches after coercion', async () => {
        await expect(importScenarioFromFile(fileFor({ boardType: ['square8'] }))).rejects.toThrow(
          'Invalid scenario file'
        );
      });

      it.each([2, 3, 4])(
        'imports a copied %i-player snapshot without generating another board',
        async (numPlayers) => {
          const real = jest.requireActual<typeof serialization>(
            '../../../src/shared/engine/contracts/serialization'
          );
          mockSerializeGameState.mockImplementationOnce(real.serializeGameState);
          const game = createTestGameState({ numPlayers, currentPlayer: 1, rngSeed: 0 });
          const fixture = buildTestFixtureFromGameState(game);
          mockSerializeGameState.mockClear();
          const scenario = await importScenarioFromFile(createMockFile(JSON.stringify(fixture)));
          expect(scenario.playerCount).toBe(numPlayers);
          expect(scenario.state.rngSeed).toBe(0);
          expect(scenario.state.players).toHaveLength(numPlayers);
          expect(scenario.selfPlayMeta?.moves).toBeUndefined();
          expect(mockSerializeGameState).not.toHaveBeenCalled();
        }
      );

      describe('moves-only fixture history', () => {
        const action = { type: 'place_ring', player: 1, to: { x: 2, y: 3 } };

        it.each([null, false, 0, 'not a list', { length: 1 }])(
          'rejects a malformed action list instead of creating a fresh game (#%#)',
          async (moveHistory) => {
            await expect(importAndSaveScenarioFromFile(fileFor({ moveHistory }))).rejects.toThrow(
              /Invalid scenario file:[\s\S]*moveHistory/
            );
            expect(mockSaveCustomScenario).not.toHaveBeenCalled();
          }
        );

        it.each([
          null,
          'place_ring',
          4,
          {},
          { player: 1 },
          { type: 'skip_placement' },
          { ...action, type: 'unknown' },
          { ...action, player: '1' },
          { ...action, player: 3 },
          { ...action, moveNumber: 1 },
          { ...action, moveNumber: null },
          { ...action, to: null },
          { ...action, to: { x: 1, y: '2' } },
        ])('rejects the unreadable second action without saving a prefix (#%#)', async (bad) => {
          const file = fileFor({ moveHistory: [action, bad] });
          await expect(importAndSaveScenarioFromFile(file)).rejects.toThrow(/moveHistory\[1\]/);
          expect(mockSaveCustomScenario).not.toHaveBeenCalled();
        });

        it('still accepts an omitted list, compact moves and an authoritative snapshot', async () => {
          const empty = await importScenarioFromFile(fileFor({}));
          expect(empty.selfPlayMeta).toMatchObject({ totalMoves: 0, moves: [] });
          const compact = await importScenarioFromFile(fileFor({ moveHistory: [action] }));
          expect(compact.selfPlayMeta).toMatchObject({ totalMoves: 1 });
          expect(compact.selfPlayMeta?.moves).toEqual([action]);
          const snapshot = await importScenarioFromFile(
            fileFor({ state: validScenarioData.state, moveHistory: [null] })
          );
          expect(snapshot.state).toEqual(validScenarioData.state);
          expect(snapshot.selfPlayMeta?.moves).toBeUndefined();
        });

        it('does not infer a start from an invalid snapshot history', async () => {
          const file = fileFor({ state: { ...validScenarioData.state, moveHistory: {} } });
          await expect(importAndSaveScenarioFromFile(file)).rejects.toThrow(
            'Invalid scenario file'
          );
          expect(mockSaveCustomScenario).not.toHaveBeenCalled();
        });
      });

      it.each(['12', 1.25, null, 0, 42])(
        'keeps moves-only imports playable with seed %p',
        async (rngSeed) => {
          const moveHistory = [{ type: 'place_ring', player: 1, to: { x: 0, y: 0 } }];
          const scenario = await importScenarioFromFile(fileFor({ rngSeed, moveHistory }));
          expect(scenario.playerCount).toBe(2);
          expect(scenario.state.players).toHaveLength(2);
          expect(scenario.selfPlayMeta?.moves).toEqual(moveHistory);
          expect(Number.isSafeInteger(scenario.state.rngSeed)).toBe(true);
          if (typeof rngSeed === 'number' && Number.isSafeInteger(rngSeed)) {
            expect(scenario.state.rngSeed).toBe(rngSeed);
          }
        }
      );
    });

    describe('imported scenario metadata', () => {
      const read = (fields: Record<string, unknown>) =>
        importScenarioFromFile(createMockFile(JSON.stringify({ ...validScenarioData, ...fields })));

      it.each([
        { category: 'missing', difficulty: 'unknown' },
        { category: 12, difficulty: false },
        { category: { label: 'capture' }, difficulty: ['advanced'] },
        { category: '__proto__', difficulty: 'constructor' },
      ])('ignores invalid labels in %j', async (fields) => {
        const scenario = await read(fields);
        expect(scenario.category).toBe('custom');
        expect(scenario.difficulty).toBeUndefined();
        expect(scenario.state).toEqual(validScenarioData.state);
      });

      it('keeps valid labels, whitespace and tag order', async () => {
        const labels = {
          category: 'capture',
          difficulty: 'advanced',
          description: '  Win this turn  ',
          tags: ['Strategy', 'Rules_capture'],
        };
        expect(await read(labels)).toMatchObject(labels);
      });

      it('passes only displayable text to the save operation', async () => {
        const file = createMockFile(
          JSON.stringify({
            ...validScenarioData,
            description: { note: 'old' },
            category: ['capture'],
            difficulty: 3,
            tags: [1, 'keep', null, {}, ['nested'], 'also keep'],
          })
        );
        const scenario = await importAndSaveScenarioFromFile(file);
        expect(scenario).toMatchObject({
          description: '',
          category: 'custom',
          tags: ['keep', 'also keep'],
          state: validScenarioData.state,
        });
        expect(scenario.difficulty).toBeUndefined();
        expect(mockSaveCustomScenario).toHaveBeenCalledTimes(1);
        expect(mockSaveCustomScenario).toHaveBeenCalledWith(scenario);
      });

      it('does not coerce arbitrary JSON into labels', async () => {
        const scenario = await read({ description: { toString: null }, tags: 'bad' });
        expect(scenario.description).toBe('');
        expect(scenario.tags).toEqual([]);
      });

      it('keeps only text tags in a sandbox fixture', async () => {
        const scenario = await read({
          kind: 'ringrift_sandbox_fixture_v1',
          tags: [{ toString: null }, 'opening', false],
        });
        expect(scenario.tags).toEqual(['opening']);
      });

      it('retains the default fixture labels when no text tags remain', async () => {
        const scenario = await read({ kind: 'ringrift_sandbox_fixture_v1', tags: [false] });
        expect(scenario.tags).toEqual(['sandbox', 'fixture']);
      });
    });

    it('should import valid scenario file', async () => {
      const file = createMockFile(JSON.stringify(validScenarioData));
      const scenario = await importScenarioFromFile(file);

      expect(scenario.name).toBe('Imported Scenario');
      expect(scenario.description).toBe('Test import');
    });

    it('should generate new ID with imported prefix', async () => {
      const file = createMockFile(JSON.stringify(validScenarioData));
      const scenario = await importScenarioFromFile(file);

      expect(scenario.id).toMatch(/^imported_/);
    });

    it('should set source as custom', async () => {
      const file = createMockFile(JSON.stringify(validScenarioData));
      const scenario = await importScenarioFromFile(file);

      expect(scenario.source).toBe('custom');
    });

    it('should throw on invalid JSON', async () => {
      const file = createMockFile('not valid json {{');

      await expect(importScenarioFromFile(file)).rejects.toThrow('Invalid JSON file');
    });

    it('should throw on missing id field', async () => {
      const data = { ...validScenarioData };
      delete (data as any).id;
      const file = createMockFile(JSON.stringify(data));

      await expect(importScenarioFromFile(file)).rejects.toThrow('Missing or invalid "id" field');
    });

    it('should throw on missing name field', async () => {
      const data = { ...validScenarioData };
      delete (data as any).name;
      const file = createMockFile(JSON.stringify(data));

      await expect(importScenarioFromFile(file)).rejects.toThrow('Missing or invalid "name" field');
    });

    it('should throw on missing state field', async () => {
      const data = { ...validScenarioData };
      delete (data as any).state;
      const file = createMockFile(JSON.stringify(data));

      await expect(importScenarioFromFile(file)).rejects.toThrow(
        'Missing or invalid "state" field'
      );
    });

    it('should throw on missing boardType field', async () => {
      const data = { ...validScenarioData };
      delete (data as any).boardType;
      const file = createMockFile(JSON.stringify(data));

      await expect(importScenarioFromFile(file)).rejects.toThrow(
        'Missing or invalid "boardType" field'
      );
    });

    it('should throw on missing state.board', async () => {
      const data = {
        ...validScenarioData,
        state: { ...validScenarioData.state, board: undefined },
      };
      const file = createMockFile(JSON.stringify(data));

      await expect(importScenarioFromFile(file)).rejects.toThrow('Invalid state: missing "board"');
    });

    it('should throw on missing state.players', async () => {
      const data = {
        ...validScenarioData,
        state: { ...validScenarioData.state, players: undefined },
      };
      const file = createMockFile(JSON.stringify(data));

      await expect(importScenarioFromFile(file)).rejects.toThrow(
        'Invalid state: missing "players"'
      );
    });

    it('should throw on missing state.currentPlayer', async () => {
      const data = {
        ...validScenarioData,
        state: { ...validScenarioData.state, currentPlayer: undefined },
      };
      const file = createMockFile(JSON.stringify(data));

      await expect(importScenarioFromFile(file)).rejects.toThrow(
        'Invalid state: missing "currentPlayer"'
      );
    });

    it('should throw on missing state.currentPhase', async () => {
      const data = {
        ...validScenarioData,
        state: { ...validScenarioData.state, currentPhase: undefined },
      };
      const file = createMockFile(JSON.stringify(data));

      await expect(importScenarioFromFile(file)).rejects.toThrow(
        'Invalid state: missing "currentPhase"'
      );
    });

    it('should handle missing optional fields', async () => {
      const minimalData = {
        id: 'minimal',
        name: 'Minimal',
        boardType: 'square8',
        state: validScenarioData.state,
      };
      const file = createMockFile(JSON.stringify(minimalData));
      const scenario = await importScenarioFromFile(file);

      expect(scenario.description).toBe('');
      expect(scenario.category).toBe('custom');
      expect(scenario.tags).toEqual([]);
      expect(scenario.playerCount).toBe(2); // default
    });

    it('should preserve tags if provided', async () => {
      const data = { ...validScenarioData, tags: ['tag1', 'tag2'] };
      const file = createMockFile(JSON.stringify(data));
      const scenario = await importScenarioFromFile(file);

      expect(scenario.tags).toEqual(['tag1', 'tag2']);
    });

    it('should throw on non-object input', async () => {
      const file = createMockFile(JSON.stringify('just a string'));

      await expect(importScenarioFromFile(file)).rejects.toThrow('not an object');
    });

    it('should throw on null input', async () => {
      const file = createMockFile(JSON.stringify(null));

      await expect(importScenarioFromFile(file)).rejects.toThrow('not an object');
    });
  });
});
