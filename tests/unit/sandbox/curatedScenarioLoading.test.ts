import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { filterScenarios, loadCuratedScenarios } from '../../../src/client/sandbox/scenarioLoader';

describe('curated catalog', () => {
  const original = globalThis.fetch;
  const valid = {
    id: 'practice',
    name: 'Practice',
    description: 'Explore stacks',
    tags: ['test'],
    category: 'learning',
    difficulty: 'beginner',
    boardType: 'square8',
    playerCount: 2,
    source: 'curated',
    state: {},
    onboarding: true,
    rulesSnippet: 'Try a placement.',
  };
  let warn: jest.SpyInstance;

  beforeEach(() => {
    warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
  });
  afterEach(() => {
    warn.mockRestore();
    globalThis.fetch = original;
  });

  function load(bundle: unknown) {
    globalThis.fetch = jest.fn().mockResolvedValue({ ok: true, json: async () => bundle });
    return loadCuratedScenarios();
  }

  it.each([null, {}, { scenarios: null }, { scenarios: {} }])(
    'returns an empty list for %j',
    async (bundle) => {
      await expect(load(bundle)).resolves.toEqual([]);
      expect(warn).toHaveBeenCalledTimes(1);
    }
  );

  it('keeps healthy scenarios searchable and warns once about unusable cards', async () => {
    const scenarios = [
      null,
      'bad',
      { ...valid, id: undefined },
      valid,
      { ...valid, tags: {} },
      { ...valid, boardType: null },
      { ...valid, playerCount: 'two' },
    ];
    const result = await load({ scenarios });
    expect(filterScenarios(result, { searchQuery: 'EXPLORE' })).toEqual([valid]);
    expect(filterScenarios(result, { category: 'learning', boardType: 'square8' })).toEqual([
      valid,
    ]);
    expect(result).toEqual([valid]);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('6'));
  });

  it('repairs display fields before searching, rendering or reading tag prefixes', async () => {
    const damaged = {
      ...valid,
      id: 'damaged',
      name: 123,
      description: null,
      tags: [null, 'Rules_match', {}],
      rulesSnippet: { text: 'bad' },
      category: '__proto__',
      difficulty: 'constructor',
    };
    const result = await load({ scenarios: [damaged, valid] });
    expect(filterScenarios(result, { searchQuery: 'rule' })).toEqual([result[0]]);
    expect(result[0]).toMatchObject({
      name: 'damaged',
      description: '',
      tags: ['Rules_match'],
      category: 'custom',
    });
    expect(result[0].difficulty).toBeUndefined();
    expect(result[0].rulesSnippet).toBeUndefined();
    expect(result[1]).toEqual(valid);
    expect(damaged.tags).toEqual([null, 'Rules_match', {}]);
  });

  it.each(['public', 'src/client/public'])('preserves all entries in %s', async (folder) => {
    const file = resolve(__dirname, '../../..', folder, 'scenarios/curated.json');
    const bundle = JSON.parse(readFileSync(file, 'utf8')) as { scenarios: unknown[] };
    expect(bundle.scenarios.length).toBeGreaterThan(0);
    await expect(load(bundle)).resolves.toStrictEqual(bundle.scenarios);
    expect(globalThis.fetch).toHaveBeenCalledWith('/scenarios/curated.json');
    expect(warn).not.toHaveBeenCalled();
  });
});
