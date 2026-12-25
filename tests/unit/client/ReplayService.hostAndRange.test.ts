import { ReplayService } from '../../../src/client/services/ReplayService';

describe('ReplayService host detection and query-range validation', () => {
  const savedLocationDesc = Object.getOwnPropertyDescriptor(window, 'location');
  const savedFetch = globalThis.fetch;
  const savedEnvUrl = process.env.RINGRIFT_AI_SERVICE_URL;

  function setWindowLocation(loc: { protocol: string; hostname: string; origin: string }) {
    Object.defineProperty(window, 'location', {
      configurable: true,
      writable: true,
      value: loc,
    });
  }

  beforeEach(() => {
    delete process.env.RINGRIFT_AI_SERVICE_URL;
  });

  afterEach(() => {
    if (savedLocationDesc) {
      Object.defineProperty(window, 'location', savedLocationDesc);
    }
    if (savedEnvUrl === undefined) {
      delete process.env.RINGRIFT_AI_SERVICE_URL;
    } else {
      process.env.RINGRIFT_AI_SERVICE_URL = savedEnvUrl;
    }
    globalThis.fetch = savedFetch;
  });

  it('does not treat attacker hostnames containing "localhost" as local dev, and recognizes IPv6 loopback', async () => {
    const fetchMock = jest.fn().mockResolvedValue({
      ok: true,
      json: async () => ({ totalGames: 0, totalMoves: 0, boardTypes: {}, playerCounts: {} }),
    });
    globalThis.fetch = fetchMock as unknown as typeof fetch;

    setWindowLocation({
      protocol: 'http:',
      hostname: 'evil-localhost.example.com',
      origin: 'http://evil-localhost.example.com',
    });
    const prodSvc = new ReplayService();
    await prodSvc.getStats();
    expect(fetchMock).toHaveBeenLastCalledWith(
      'http://evil-localhost.example.com/api/replay/stats',
      expect.any(Object)
    );

    setWindowLocation({
      protocol: 'http:',
      hostname: '[::1]',
      origin: 'http://[::1]:3000',
    });
    const ipv6Svc = new ReplayService();
    await ipv6Svc.getStats();
    expect(fetchMock).toHaveBeenLastCalledWith(
      'http://localhost:8001/api/replay/stats',
      expect.any(Object)
    );
  });

  it('rejects invalid start, end, limit, and moveNumber bounds before calling fetch', async () => {
    const fetchMock = jest.fn();
    globalThis.fetch = fetchMock as unknown as typeof fetch;
    const svc = new ReplayService('http://localhost:8001');

    await expect(svc.getMoves('g1', -1, 10, 100)).rejects.toThrow('Invalid replay move range.');
    await expect(svc.getMoves('g1', Number.NaN, 10, 100)).rejects.toThrow(
      'Invalid replay move range.'
    );
    await expect(svc.getMoves('g1', 5, 3, 100)).rejects.toThrow('Invalid replay move range.');
    await expect(svc.getMoves('g1', 0, undefined, 0)).rejects.toThrow('Invalid replay move range.');
    await expect(svc.getChoices('g1', -1)).rejects.toThrow(
      'Invalid replay position for the requested move.'
    );
    await expect(svc.getChoices('g1', 1.5)).rejects.toThrow(
      'Invalid replay position for the requested move.'
    );
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
