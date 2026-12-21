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

  async function capture(reason: unknown) {
    const fetchMock = jest.fn().mockResolvedValue({ ok: true });
    g.fetch = fetchMock;
    const { reportClientError } = load();
    await reportClientError(reason, { type: 'unhandledrejection' });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const body: string = fetchMock.mock.calls[0][1].body;
    return { body, report: JSON.parse(body) };
  }

  it('reports the short diagnostic without copying a rejected request', async () => {
    const reason = {
      name: 'ClientFailure',
      message: 'Could not join',
      code: 'FULL',
      request: { draft: 'example-draft' },
      extra: 'example-note',
    };
    const { body, report } = await capture(reason);
    expect(body).not.toMatch(/example-draft|example-note/);
    expect(report).toMatchObject({
      name: reason.name,
      message: '[FULL] Could not join',
      type: 'unhandledrejection',
    });
    expect(reason.request.draft).toBe('example-draft');
  });

  it('bounds the object summary before sending it', async () => {
    const large = 'x'.repeat(100_000);
    const { body, report } = await capture({
      name: large,
      code: large,
      message: large,
      detail: large,
    });
    expect(report.name.length).toBeLessThanOrEqual(200);
    expect(report.message.length).toBeLessThanOrEqual(500);
    expect(report.message).toContain('] ');
    expect(body.length).toBeLessThan(2000);
  });

  it('never calls custom serializers or getters on a rejected object', async () => {
    const toJSON = jest.fn(() => 'example-board');
    const message = jest.fn(() => 'example-draft');
    const reason = Object.defineProperty({ toJSON }, 'message', { get: message });
    const { body, report } = await capture(reason);
    expect(toJSON).not.toHaveBeenCalled();
    expect(message).not.toHaveBeenCalled();
    expect(body).not.toMatch(/example-board|example-draft/);
    expect(report.message).toBe('Non-Error rejection (object)');
  });

  it('summarizes circular failures without traversing them', async () => {
    const reason: Record<string, unknown> = { board: 'example-board' };
    reason.cause = reason;
    const { body, report } = await capture(reason);
    expect(body).not.toContain('example-board');
    expect(report.message).toBe('Non-Error rejection (object)');
  });

  it.each([42, null, undefined, Symbol('local'), false, BigInt(10)])(
    'reports a short type for a non-string primitive (case %#)',
    async (value) => {
      const { report } = await capture(value);
      expect(report.message).toBe(
        `Non-Error rejection (${value === null ? 'null' : typeof value})`
      );
    }
  );

  it('preserves ordinary string diagnostics', async () => {
    const { report } = await capture('Game disconnected');
    expect(report.message).toBe('Game disconnected');
  });

  it('does not throw when fetch is not a function', async () => {
    g.fetch = undefined;
    const { reportClientError } = load();
    await expect(reportClientError(new Error('x'))).resolves.toBeUndefined();
  });
});
