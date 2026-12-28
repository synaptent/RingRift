/**
 * Tests for scenarioLoader utilities.
 */

import {
  vectorToScenario,
  loadCustomScenarios,
  saveCustomScenario,
  deleteCustomScenario,
  filterScenarios,
} from '../../../src/client/sandbox/scenarioLoader';
import type { ContractTestVector } from '../../../src/client/sandbox/scenarioTypes';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';
import {
  CUSTOM_SCENARIOS_STORAGE_KEY,
  MAX_CUSTOM_SCENARIOS,
} from '../../../src/client/sandbox/scenarioTypes';

// Mock localStorage
const localStorageMock = (() => {
  let store: Record<string, string> = {};
  return {
    getItem: jest.fn((key: string) => store[key] ?? null),
    setItem: jest.fn((key: string, value: string) => {
      store[key] = value;
    }),
    removeItem: jest.fn((key: string) => {
      delete store[key];
    }),
    clear: jest.fn(() => {
      store = {};
    }),
  };
})();

Object.defineProperty(window, 'localStorage', {
  value: localStorageMock,
});

// Mock fetch for async loading functions
global.fetch = jest.fn();

describe('scenarioLoader', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    localStorageMock.clear();
  });

  describe('vectorToScenario', () => {
    const createMockVector = (id: string): ContractTestVector => ({
      id,
      description: 'Test vector description',
      category: 'placement',
      tags: ['test', 'unit'],
      createdAt: '2024-01-01T00:00:00.000Z',
      input: {
        state: {
          board: {
            type: 'square8',
            cells: [],
          },
          players: [{ id: 1 }, { id: 2 }],
          currentPlayer: 1,
          currentPhase: 'ring_placement',
        },
        move: { type: 'place_ring', to: { x: 0, y: 0 } },
      },
      expected: {
        valid: true,
      },
    });

    it('should convert vector to loadable scenario', () => {
      const vector = createMockVector('placement.initial.center');
      const scenario = vectorToScenario(vector);

      expect(scenario.id).toBe('placement.initial.center');
      expect(scenario.description).toBe('Test vector description');
      expect(scenario.category).toBe('placement');
      expect(scenario.boardType).toBe('square8');
      expect(scenario.playerCount).toBe(2);
      expect(scenario.source).toBe('vector');
    });

    it('should format vector name from ID', () => {
      const vector = createMockVector('capture.basic_capture.diagonal');
      const scenario = vectorToScenario(vector);

      expect(scenario.name).toBe('Capture: basic capture: diagonal');
    });

    it('should preserve tags from vector', () => {
      const vector = createMockVector('test.vector');
      const scenario = vectorToScenario(vector);

      expect(scenario.tags).toEqual(['test', 'unit']);
    });

    it('should include suggested move', () => {
      const vector = createMockVector('test.vector');
      const scenario = vectorToScenario(vector);

      expect(scenario.suggestedMove).toEqual({ type: 'place_ring', to: { x: 0, y: 0 } });
    });

    it('should handle empty tags', () => {
      const vector = createMockVector('test.vector');
      delete (vector as any).tags;
      const scenario = vectorToScenario(vector);

      expect(scenario.tags).toEqual([]);
    });
  });

  describe('loadCustomScenarios', () => {
    const createMockScenario = (id: string): LoadableScenario => ({
      id,
      name: `Scenario ${id}`,
      description: 'Test scenario',
      category: 'custom',
      tags: [],
      boardType: 'square8',
      playerCount: 2,
      state: {} as any,
    });

    it('should return empty array when no scenarios stored', () => {
      const scenarios = loadCustomScenarios();
      expect(scenarios).toEqual([]);
    });

    describe('ambiguous scenario IDs', () => {
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const target = createMockScenario('target');
      const second = { ...target, name: 'Another position', state: { currentPlayer: 2 } };

      beforeEach(() => {
        jest.spyOn(console, 'error').mockImplementation(() => {});
      });

      afterEach(() => {
        jest.restoreAllMocks();
      });

      describe.each([
        ['visible', second],
        ['unreadable', { ...second, tags: null }],
      ])('with a second %s row', (_label, duplicate) => {
        const stored = JSON.stringify([target, createMockScenario('other'), duplicate], null, 2);

        beforeEach(() => {
          localStorageMock.setItem(key, stored);
          localStorageMock.setItem.mockClear();
        });

        it('refuses to delete multiple positions via one ID', () => {
          expect(deleteCustomScenario('target')).toBe(false);
          expect(localStorageMock.setItem).not.toHaveBeenCalled();
          expect(localStorageMock.getItem(key)).toBe(stored);
        });

        it('refuses to overwrite multiple positions via one ID', () => {
          expect(() => saveCustomScenario({ ...target, name: 'Replacement' })).toThrow();
          expect(localStorageMock.setItem).not.toHaveBeenCalled();
          expect(localStorageMock.getItem(key)).toBe(stored);
        });

        it('still lets the player edit a different position', () => {
          const updated = { ...createMockScenario('other'), name: 'Updated' };
          saveCustomScenario(updated);
          expect(localStorageMock.getItem(key)).toBe(JSON.stringify([updated, target, duplicate]));
          expect(deleteCustomScenario('other')).toBe(true);
          expect(localStorageMock.getItem(key)).toBe(JSON.stringify([target, duplicate]));
        });
      });
    });

    describe('scenario storage failure', () => {
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const original = JSON.stringify([createMockScenario('one'), createMockScenario('two')]);

      beforeEach(() => {
        localStorageMock.setItem(key, original);
        localStorageMock.setItem.mockClear();
        localStorageMock.getItem.mockImplementationOnce(() => {
          throw new Error('Storage temporarily unavailable');
        });
        jest.spyOn(console, 'warn').mockImplementation(() => {});
        jest.spyOn(console, 'error').mockImplementation(() => {});
      });

      afterEach(() => {
        jest.restoreAllMocks();
      });

      it('leaves existing positions intact when a save cannot read them', () => {
        expect(() => saveCustomScenario(createMockScenario('new'))).toThrow();
        expect(localStorageMock.setItem).not.toHaveBeenCalled();
        expect(localStorageMock.getItem(key)).toBe(original);
        saveCustomScenario(createMockScenario('new'));
        expect(loadCustomScenarios().map((s) => s.id)).toEqual(['new', 'one', 'two']);
      });

      it('does not erase unrelated positions when a delete cannot read them', () => {
        expect(deleteCustomScenario('one')).toBe(false);
        expect(localStorageMock.setItem).not.toHaveBeenCalled();
        expect(localStorageMock.getItem(key)).toBe(original);
        expect(deleteCustomScenario('one')).toBe(true);
        expect(loadCustomScenarios().map((s) => s.id)).toEqual(['two']);
      });

      it('still recovers on the next display read', () => {
        expect(loadCustomScenarios()).toEqual([]);
        expect(localStorageMock.setItem).not.toHaveBeenCalled();
        expect(loadCustomScenarios().map((s) => s.id)).toEqual(['one', 'two']);
      });
    });

    it('should return stored scenarios', () => {
      const mockScenarios = [createMockScenario('1'), createMockScenario('2')];
      localStorageMock.getItem.mockReturnValueOnce(JSON.stringify(mockScenarios));

      const scenarios = loadCustomScenarios();

      expect(scenarios).toEqual(mockScenarios);
    });

    it('should handle invalid JSON gracefully', () => {
      localStorageMock.getItem.mockReturnValueOnce('invalid json {{{');

      const consoleSpy = jest.spyOn(console, 'warn').mockImplementation();
      const scenarios = loadCustomScenarios();

      expect(scenarios).toEqual([]);
      expect(consoleSpy).toHaveBeenCalled();
      consoleSpy.mockRestore();
    });

    describe('corrupted stored values', () => {
      let warnSpy: jest.SpyInstance;
      beforeEach(() => {
        warnSpy = jest.spyOn(console, 'warn').mockImplementation();
      });
      afterEach(() => {
        warnSpy.mockRestore();
      });

      it.each([
        ['an object', '{}'],
        ['a string', '"x"'],
        ['null', 'null'],
        ['a number', '42'],
      ])('should return [] and warn once when stored value is %s', (_label, raw) => {
        localStorageMock.getItem.mockReturnValueOnce(raw);

        expect(loadCustomScenarios()).toEqual([]);
        expect(warnSpy).toHaveBeenCalledTimes(1);
      });

      describe('damaged scenario metadata', () => {
        it.each<[string, Record<string, unknown>]>([
          ['name', { name: null }],
          ['description', { description: { text: 'legacy' } }],
          ['tags', { tags: [null, false, 3] }],
        ])('still finds a valid position beside an invalid %s', (_label, fields) => {
          const keep = {
            ...createMockScenario('kept'),
            description: 'closing a line',
            tags: ['Bridge'],
          };
          const broken = { ...createMockScenario('broken'), ...fields };
          localStorageMock.getItem.mockReturnValueOnce(JSON.stringify([broken, keep]));
          const loaded = loadCustomScenarios();
          expect(loaded).toHaveLength(2);
          for (const searchQuery of ['KePt', 'CLOSING', 'bRiDge']) {
            expect(filterScenarios(loaded, { searchQuery })).toEqual([keep]);
          }
        });

        it('keeps usable tags and the board without writing display repairs to storage', () => {
          const key = CUSTOM_SCENARIOS_STORAGE_KEY;
          const saved = {
            ...createMockScenario('damaged'),
            state: { board: { type: 'square8' }, currentPlayer: 2 },
            name: { text: 'Old name' },
            description: null,
            category: { invalid: true },
            difficulty: '__proto__',
            tags: [42, 'Defense', null, 'Rules_capture'],
          };
          localStorageMock.setItem(key, JSON.stringify([saved]));
          localStorageMock.setItem.mockClear();
          const loaded = loadCustomScenarios();
          expect(loaded).toHaveLength(1);
          expect(loaded[0].name).toBe(saved.id);
          expect(loaded[0].category).toBe('custom');
          expect(loaded[0].difficulty).toBeUndefined();
          expect(loaded[0].description).toBe('');
          expect(loaded[0].tags).toEqual(['Defense', 'Rules_capture']);
          expect(loaded[0].state).toEqual(saved.state);
          expect(filterScenarios(loaded, { searchQuery: 'DEFENSE' })).toEqual(loaded);
          expect(localStorageMock.setItem).not.toHaveBeenCalled();
          saveCustomScenario(createMockScenario('other'));
          expect(deleteCustomScenario('other')).toBe(true);
          expect(localStorageMock.getItem(key)).toBe(JSON.stringify([saved]));
        });
        it('preserves unreadable rows on unrelated saves and deletes', () => {
          const key = CUSTOM_SCENARIOS_STORAGE_KEY;
          const other = createMockScenario('other');
          const broken = [
            { state: { value: 42 } },
            null,
            'old format',
            { ...createMockScenario('bad-tags'), tags: 123 },
            { ...createMockScenario('bad-board'), boardType: {} },
            { ...createMockScenario('bad-count'), playerCount: [] },
          ];
          localStorageMock.setItem(key, JSON.stringify([other, ...broken]));
          expect(loadCustomScenarios()).toEqual([other]);
          expect(deleteCustomScenario('other')).toBe(true);
          expect(localStorageMock.getItem(key)).toBe(JSON.stringify(broken));
          saveCustomScenario(other);
          expect(localStorageMock.getItem(key)).toBe(JSON.stringify([other, ...broken]));
        });

        it('counts only visible positions and keeps every unreadable row in order', () => {
          const key = CUSTOM_SCENARIOS_STORAGE_KEY;
          const saved = Array.from({ length: MAX_CUSTOM_SCENARIOS - 1 }, (_, i) =>
            createMockScenario(String(i))
          );
          const hidden = { state: { board: {} } };
          localStorageMock.setItem(key, JSON.stringify([hidden, ...saved, null]));
          const first = createMockScenario('new');
          saveCustomScenario(first);
          expect(loadCustomScenarios()).toEqual([first, ...saved]);
          const full = JSON.stringify([first, hidden, ...saved, null]);
          expect(localStorageMock.getItem(key)).toBe(full);
          expect(() => saveCustomScenario(createMockScenario('overflow'))).toThrow(
            /Nothing was removed/
          );
          expect(localStorageMock.getItem(key)).toBe(full);
        });
      });

      it('should keep only valid entries from a mixed array', () => {
        const valid = createMockScenario('ok');
        localStorageMock.getItem.mockReturnValueOnce(
          JSON.stringify([valid, null, { name: 'no id', tags: [] }, { id: 'no-tags' }, 'x'])
        );

        const scenarios = loadCustomScenarios();

        expect(scenarios.map((s) => s.id)).toEqual(['ok']);
      });

      it('should return a valid stored array unchanged', () => {
        const stored = [createMockScenario('a'), createMockScenario('b'), createMockScenario('c')];
        localStorageMock.getItem.mockReturnValueOnce(JSON.stringify(stored));

        const scenarios = loadCustomScenarios();

        expect(scenarios).toHaveLength(3);
        expect(scenarios.map((s) => s.id)).toEqual(['a', 'b', 'c']);
      });

      it.each([
        '[{"id":"first","name":"Endgame"},\n{"id":"second"',
        ' {"id":"single","state":{"turn":3}} ',
        '"old format"',
        'null',
      ])('keeps the original list through save, replacement and deletion (#%#)', (raw) => {
        const key = CUSTOM_SCENARIOS_STORAGE_KEY;
        localStorageMock.setItem(key, raw);
        localStorageMock.setItem.mockClear();
        const issue = jest.fn();
        expect(loadCustomScenarios(issue)).toEqual([]);
        expect(localStorageMock.setItem).not.toHaveBeenCalled();

        saveCustomScenario(createMockScenario('first'));
        expect(localStorageMock.setItem).toHaveBeenCalledTimes(1);
        const fresh = JSON.parse(localStorageMock.getItem(key) ?? 'null');
        expect(fresh).toEqual([expect.objectContaining({ id: 'first' }), { damagedList: raw }]);
        saveCustomScenario(createMockScenario('first'));
        expect(loadCustomScenarios(issue).map((s) => s.id)).toEqual(['first']);
        expect(deleteCustomScenario('first')).toBe(true);
        expect(loadCustomScenarios(issue)).toEqual([]);
        expect(issue.mock.calls).toEqual([
          [{ damagedList: raw }],
          [{ damagedList: raw }],
          [{ damagedList: raw }],
        ]);
        expect(localStorageMock.getItem(key)).toBe(JSON.stringify([{ damagedList: raw }]));
      });

      it('preserves the only copy if the new save and damaged text do not fit', () => {
        const key = CUSTOM_SCENARIOS_STORAGE_KEY;
        const truncated = '[{"id":"previous"';
        localStorageMock.setItem(key, truncated);
        const error = jest.spyOn(console, 'error').mockImplementation(() => {});
        try {
          localStorageMock.setItem.mockImplementationOnce(() => {
            throw new Error('Quota exceeded');
          });
          expect(() => saveCustomScenario(createMockScenario('new'))).toThrow(/failed to save/i);
          expect(localStorageMock.getItem(key)).toBe(truncated);
        } finally {
          error.mockRestore();
        }
      });

      it('should let saveCustomScenario succeed after a corrupted value', () => {
        localStorageMock.setItem(CUSTOM_SCENARIOS_STORAGE_KEY, '{"oops":true}');

        saveCustomScenario(createMockScenario('fresh'));

        expect(loadCustomScenarios().map((s) => s.id)).toEqual(['fresh']);
      });
    });

    it('should use correct storage key', () => {
      loadCustomScenarios();
      expect(localStorageMock.getItem).toHaveBeenCalledWith(CUSTOM_SCENARIOS_STORAGE_KEY);
    });
  });

  describe('saveCustomScenario', () => {
    const createMockScenario = (id: string): LoadableScenario => ({
      id,
      name: `Scenario ${id}`,
      description: 'Test scenario',
      category: 'custom',
      tags: [],
      boardType: 'square8',
      playerCount: 2,
      state: {} as any,
    });

    it('should save new scenario', () => {
      const scenario = createMockScenario('new-1');
      saveCustomScenario(scenario);

      expect(localStorageMock.setItem).toHaveBeenCalledWith(
        CUSTOM_SCENARIOS_STORAGE_KEY,
        expect.stringContaining('new-1')
      );
    });

    it('should add new scenario at front', () => {
      const existing = [createMockScenario('old-1')];
      localStorageMock.getItem.mockReturnValueOnce(JSON.stringify(existing));

      const newScenario = createMockScenario('new-1');
      saveCustomScenario(newScenario);

      const savedArg = localStorageMock.setItem.mock.calls[0][1];
      const saved = JSON.parse(savedArg);
      expect(saved[0].id).toBe('new-1');
      expect(saved[1].id).toBe('old-1');
    });

    it('should replace scenario with same ID', () => {
      const existing = [createMockScenario('same-id')];
      localStorageMock.getItem.mockReturnValueOnce(JSON.stringify(existing));

      const updated = createMockScenario('same-id');
      updated.name = 'Updated Name';
      saveCustomScenario(updated);

      const savedArg = localStorageMock.setItem.mock.calls[0][1];
      const saved = JSON.parse(savedArg);
      expect(saved).toHaveLength(1);
      expect(saved[0].name).toBe('Updated Name');
    });

    it.each([MAX_CUSTOM_SCENARIOS, MAX_CUSTOM_SCENARIOS + 2])(
      'refuses a new position without a write when %i visible positions are saved',
      (count) => {
        const existing = Array.from({ length: count }, (_, i) => createMockScenario(String(i)));
        const original = JSON.stringify(existing, null, 2);
        localStorageMock.setItem(CUSTOM_SCENARIOS_STORAGE_KEY, original);
        localStorageMock.setItem.mockClear();
        expect(() => saveCustomScenario(createMockScenario('new-one'))).toThrow(/20/);
        expect(localStorageMock.setItem).not.toHaveBeenCalled();
        expect(localStorageMock.getItem(CUSTOM_SCENARIOS_STORAGE_KEY)).toBe(original);
      }
    );

    it.each([MAX_CUSTOM_SCENARIOS, MAX_CUSTOM_SCENARIOS + 2])(
      'updates one of %i positions without pruning the remainder',
      (count) => {
        const [first, second, ...rest] = Array.from({ length: count }, (_, i) =>
          createMockScenario(String(i))
        );
        const updated = { ...second, name: 'Revised' };
        const key = CUSTOM_SCENARIOS_STORAGE_KEY;
        localStorageMock.setItem(key, JSON.stringify([first, null, second, ...rest]));
        saveCustomScenario(updated);
        expect(localStorageMock.getItem(key)).toBe(JSON.stringify([updated, first, null, ...rest]));
      }
    );

    it('should throw on localStorage error', () => {
      localStorageMock.setItem.mockImplementationOnce(() => {
        throw new Error('QuotaExceededError');
      });

      const scenario = createMockScenario('test');
      expect(() => saveCustomScenario(scenario)).toThrow('Failed to save scenario');
    });
  });

  describe('deleteCustomScenario', () => {
    const createMockScenario = (id: string): LoadableScenario => ({
      id,
      name: `Scenario ${id}`,
      description: 'Test scenario',
      category: 'custom',
      tags: [],
      boardType: 'square8',
      playerCount: 2,
      state: {} as any,
    });

    it.each(['[{"id":"target"', '{"id":"target"}', '"text"', '42', 'null', ''])(
      'corrupt delete preserves unreadable bytes and retries after recovery (#%#)',
      (raw) => {
        const key = CUSTOM_SCENARIOS_STORAGE_KEY;
        const error = jest.spyOn(console, 'error').mockImplementation(() => {});
        const warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
        try {
          localStorageMock.setItem(key, raw);
          localStorageMock.setItem.mockClear();
          expect(deleteCustomScenario('target')).toBe(false);
          expect(localStorageMock.setItem).not.toHaveBeenCalled();
          expect(localStorageMock.getItem(key)).toBe(raw);

          const keep = createMockScenario('keep');
          localStorageMock.setItem(key, JSON.stringify([createMockScenario('target'), keep]));
          expect(deleteCustomScenario('target')).toBe(true);
          expect(loadCustomScenarios()).toEqual([keep]);
        } finally {
          error.mockRestore();
          warn.mockRestore();
        }
      }
    );

    it('treats a missing list as an idempotent delete', () => {
      expect(deleteCustomScenario('gone')).toBe(true);
    });

    it('reports a scenario deletion failure when the browser refuses to write', () => {
      const key = CUSTOM_SCENARIOS_STORAGE_KEY;
      const original = JSON.stringify([createMockScenario('target'), createMockScenario('keep')]);
      localStorageMock.setItem(key, original);
      localStorageMock.setItem.mockImplementationOnce(() => {
        throw new Error('Storage unavailable');
      });
      const log = jest.spyOn(console, 'error').mockImplementation(() => {});
      try {
        expect(deleteCustomScenario('target')).toBe(false);
        expect(localStorageMock.getItem(key)).toBe(original);
        expect(deleteCustomScenario('target')).toBe(true);
        expect(loadCustomScenarios().map((item) => item.id)).toEqual(['keep']);
      } finally {
        log.mockRestore();
      }
    });

    it('should delete scenario by ID', () => {
      const existing = [
        createMockScenario('keep-1'),
        createMockScenario('delete-me'),
        createMockScenario('keep-2'),
      ];
      localStorageMock.getItem.mockReturnValueOnce(JSON.stringify(existing));

      expect(deleteCustomScenario('delete-me')).toBe(true);

      const savedArg = localStorageMock.setItem.mock.calls[0][1];
      const saved = JSON.parse(savedArg);
      expect(saved).toHaveLength(2);
      expect(saved.find((s: LoadableScenario) => s.id === 'delete-me')).toBeUndefined();
    });

    it('should handle deleting non-existent ID gracefully', () => {
      const existing = [createMockScenario('existing')];
      localStorageMock.getItem.mockReturnValueOnce(JSON.stringify(existing));

      expect(deleteCustomScenario('non-existent')).toBe(true);

      const savedArg = localStorageMock.setItem.mock.calls[0][1];
      const saved = JSON.parse(savedArg);
      expect(saved).toHaveLength(1);
    });
  });

  describe('filterScenarios', () => {
    const scenarios: LoadableScenario[] = [
      {
        id: '1',
        name: 'Ring Placement Tutorial',
        description: 'Learn basic placement',
        category: 'placement',
        tags: ['beginner', 'tutorial'],
        boardType: 'square8',
        playerCount: 2,
        state: {} as any,
      },
      {
        id: '2',
        name: 'Capture Mechanics',
        description: 'Advanced capture strategies',
        category: 'capture',
        tags: ['advanced', 'capture'],
        boardType: 'square8',
        playerCount: 2,
        state: {} as any,
      },
      {
        id: '3',
        name: 'Movement Guide',
        description: 'How to move pieces',
        category: 'movement',
        tags: ['beginner', 'guide'],
        boardType: 'hex11',
        playerCount: 2,
        state: {} as any,
      },
    ];

    it('should return all scenarios with no filters', () => {
      const result = filterScenarios(scenarios, {});
      expect(result).toHaveLength(3);
    });

    it('should filter by category', () => {
      const result = filterScenarios(scenarios, { category: 'placement' });
      expect(result).toHaveLength(1);
      expect(result[0].name).toBe('Ring Placement Tutorial');
    });

    it('should return all with category "all"', () => {
      const result = filterScenarios(scenarios, { category: 'all' });
      expect(result).toHaveLength(3);
    });

    it('should filter by boardType', () => {
      const result = filterScenarios(scenarios, { boardType: 'hex11' });
      expect(result).toHaveLength(1);
      expect(result[0].name).toBe('Movement Guide');
    });

    it('should return all with boardType "all"', () => {
      const result = filterScenarios(scenarios, { boardType: 'all' });
      expect(result).toHaveLength(3);
    });

    it('should filter by search query matching name', () => {
      const result = filterScenarios(scenarios, { searchQuery: 'ring' });
      expect(result).toHaveLength(1);
      expect(result[0].name).toBe('Ring Placement Tutorial');
    });

    it('should filter by search query matching description', () => {
      const result = filterScenarios(scenarios, { searchQuery: 'strategies' });
      expect(result).toHaveLength(1);
      expect(result[0].name).toBe('Capture Mechanics');
    });

    it('should filter by search query matching tags', () => {
      const result = filterScenarios(scenarios, { searchQuery: 'tutorial' });
      expect(result).toHaveLength(1);
      expect(result[0].name).toBe('Ring Placement Tutorial');
    });

    it('should be case-insensitive for search', () => {
      const result = filterScenarios(scenarios, { searchQuery: 'CAPTURE' });
      expect(result).toHaveLength(1);
      expect(result[0].name).toBe('Capture Mechanics');
    });

    it('should combine multiple filters', () => {
      const result = filterScenarios(scenarios, {
        category: 'placement',
        boardType: 'square8',
        searchQuery: 'tutorial',
      });
      expect(result).toHaveLength(1);
      expect(result[0].name).toBe('Ring Placement Tutorial');
    });

    it('should return empty array when no matches', () => {
      const result = filterScenarios(scenarios, { searchQuery: 'nonexistent' });
      expect(result).toHaveLength(0);
    });
  });
});
