import {
  filterScenarios,
  loadVectorScenarios,
  vectorToScenario,
} from '../../../src/client/sandbox/scenarioLoader';
import type { ContractTestVector } from '../../../src/client/sandbox/scenarioTypes';

describe('vector file isolation', () => {
  const original = globalThis.fetch;
  let warn: jest.SpyInstance;
  function vector(id: string) {
    return {
      id,
      description: 'Find a line',
      category: 'line_detection',
      tags: ['examples'],
      createdAt: '2026-01-01T00:00:00Z',
      input: {
        state: { board: { type: 'square8' }, players: [{}, {}] },
        move: { type: 'place_ring', to: { x: 1, y: 1 } },
      },
    };
  }
  const before = vector('placement.before');
  const after = vector('placement.after');
  const later = vector('movement.later');
  const response = (bundle: unknown) => ({ ok: true, json: async () => bundle });
  const fetchStub = jest.fn();
  beforeEach(() => {
    warn = jest.spyOn(console, 'warn').mockImplementation(() => {});
    globalThis.fetch = fetchStub.mockReset().mockResolvedValue(response({ vectors: [] }));
  });
  afterEach(() => {
    globalThis.fetch = original;
    warn.mockRestore();
  });

  it('keeps neighbors on both sides of broken entries in file order', async () => {
    const vectors = [before, null, {}, { id: 'empty', input: {} }, { ...before, id: 4 }, after];
    fetchStub
      .mockResolvedValueOnce(response({ vectors }))
      .mockResolvedValueOnce(response({ vectors: [later] }));
    const result = await loadVectorScenarios();
    expect(result.map((item) => item.id)).toEqual([before.id, after.id, later.id]);
    expect(warn).toHaveBeenCalledTimes(1);
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('placement.vectors.json'));
    expect(warn).toHaveBeenCalledWith(expect.stringContaining('4'));
  });

  it('keeps bad card metadata out of search without losing the next entry', async () => {
    const broken = [
      { ...before, tags: [{}] },
      { ...before, tags: 'text' },
      { ...before, description: null },
      { ...before, category: '__proto__' },
      { ...before, input: { state: { board: { type: {} }, players: [] } } },
    ];
    fetchStub.mockResolvedValueOnce(response({ vectors: [...broken, after] }));
    const result = await loadVectorScenarios();
    expect(filterScenarios(result, { searchQuery: 'after' }).map((row) => row.id)).toEqual([
      after.id,
    ]);
    expect(result).toHaveLength(1);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it.each([null, {}, { vectors: null }, { vectors: {} }])(
    'skips an invalid envelope %j',
    async (bundle) => {
      fetchStub
        .mockResolvedValueOnce(response(bundle))
        .mockResolvedValueOnce(response({ vectors: [later] }));
      const result = await loadVectorScenarios();
      expect(result.map((row) => row.id)).toEqual([later.id]);
      expect(warn).toHaveBeenCalledTimes(1);
    }
  );

  it.each(['network', 'http'])('continues after a %s failure', async (kind) => {
    if (kind === 'network') fetchStub.mockRejectedValueOnce(new Error('disconnected'));
    else fetchStub.mockResolvedValueOnce({ ok: false });
    fetchStub.mockResolvedValueOnce(response({ vectors: [later] }));
    expect((await loadVectorScenarios()).map((row) => row.id)).toEqual([later.id]);
    expect(warn).toHaveBeenCalledTimes(1);
  });

  it('preserves direct conversions, optional tags and extended category labels', async () => {
    const vectors = [
      before,
      { ...after, category: 'territory', tags: undefined },
    ] as unknown as ContractTestVector[];
    fetchStub.mockResolvedValueOnce(response({ vectors }));
    await expect(loadVectorScenarios()).resolves.toStrictEqual(vectors.map(vectorToScenario));
    expect(warn).not.toHaveBeenCalled();
  });
});
