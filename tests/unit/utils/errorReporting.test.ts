type ReporterModule = typeof import('../../../src/client/utils/errorReporting');
const g = globalThis as unknown as { __VITE_ENV__?: Record<string, string>; fetch?: unknown };

describe('reportClientError', () => {
  const originalViteEnv = g.__VITE_ENV__;
  const originalFetch = g.fetch;

  function load(): ReporterModule {
    g.__VITE_ENV__ = {
      ...(originalViteEnv || {}),
      VITE_ERROR_REPORTING_ENABLED: 'true',
      MODE: 'test',
    };
    let mod: ReporterModule | undefined;
    jest.isolateModules(() => {
      mod = require('../../../src/client/utils/errorReporting');
    });
    if (!mod) throw new Error('module failed to load');
    return mod;
  }

  afterEach(() => {
    g.__VITE_ENV__ = originalViteEnv;
    g.fetch = originalFetch;
  });

  it('swallows a rejected fetch without an unhandled rejection', async () => {
    const fetchMock = jest.fn().mockRejectedValue(new Error('network down'));
    g.fetch = fetchMock;
    const unhandled = jest.fn();
    process.on('unhandledRejection', unhandled);
    try {
      const { reportClientError } = load();
      await expect(reportClientError(new Error('x'))).resolves.toBeUndefined();
      await new Promise((resolve) => setTimeout(resolve, 20));
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(unhandled).not.toHaveBeenCalled();
    } finally {
      process.off('unhandledRejection', unhandled);
    }
  });

  it('posts a JSON body containing the message when fetch resolves', async () => {
    const fetchMock = jest.fn().mockResolvedValue({ ok: true });
    g.fetch = fetchMock;
    const { reportClientError } = load();
    await reportClientError(new Error('boom message'));
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const init = fetchMock.mock.calls[0][1];
    expect(init.method).toBe('POST');
    expect(JSON.parse(init.body).message).toBe('boom message');
  });

  it.each([
    ['/reset-password?token=sample-query#sample-fragment', '/reset-password'],
    ['/join/AbCd1234', '/join/:code'],
    ['/JOIN/AbCd1234?from=sample-query', '/join/:code'],
    ['/%6Aoin/AbCd1234', '/join/:code'],
    ['/game/game-123?view=sample-query#sample-fragment', '/game/game-123'],
    ['/lobby', '/lobby'],
    ['/join/%zz', undefined],
  ])('keeps only the diagnostic page address for %s', async (path, expected) => {
    const before = window.location.href;
    const state = window.history.state;
    const fetchMock = jest.fn().mockResolvedValue({ ok: true });
    g.fetch = fetchMock;
    try {
      window.history.replaceState(null, '', path);
      const { reportClientError } = load();
      const error = new Error('Board failed');
      error.stack = 'Error: Board failed at drawBoard';
      const context = { type: 'render_error', phase: 'movement' };
      await reportClientError(error, context);
      expect(fetchMock).toHaveBeenCalledTimes(1);
      const init = fetchMock.mock.calls[0][1];
      const body = JSON.parse(init.body);
      expect(body.url).toBe(expected ? window.location.origin + expected : undefined);
      expect(body).toMatchObject({
        name: error.name,
        message: error.message,
        stack: error.stack,
        context,
        type: context.type,
      });
      expect(init.referrerPolicy).toBe('no-referrer');
    } finally {
      window.history.replaceState(state, '', before);
    }
  });

  it('does not throw when fetch is not a function', async () => {
    g.fetch = undefined;
    const { reportClientError } = load();
    await expect(reportClientError(new Error('x'))).resolves.toBeUndefined();
  });
});
