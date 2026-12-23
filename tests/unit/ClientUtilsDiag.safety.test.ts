import { extractErrorMessage } from '../../src/client/utils/errorReporting';
import { FreezeDebugger } from '../../src/client/utils/freezeDebugger';

type ReporterModule = typeof import('../../src/client/utils/errorReporting');
type TelemetryModule = typeof import('../../src/client/utils/rulesUxTelemetry');

const g = globalThis as unknown as {
  __VITE_ENV__?: Record<string, string>;
  fetch?: unknown;
};

describe('client utils diagnostics safety regressions', () => {
  const origViteEnv = g.__VITE_ENV__;
  const origFetch = g.fetch;

  afterEach(() => {
    g.__VITE_ENV__ = origViteEnv;
    g.fetch = origFetch;
    jest.resetModules();
    jest.restoreAllMocks();
  });

  describe('errorReporting.ts', () => {
    function loadReporter(envOverrides: Record<string, string>): ReporterModule {
      g.__VITE_ENV__ = {
        ...(origViteEnv || {}),
        VITE_ERROR_REPORTING_ENABLED: 'true',
        MODE: 'test',
        ...envOverrides,
      };
      let mod!: ReporterModule;
      jest.isolateModules(() => {
        mod = require('../../src/client/utils/errorReporting');
      });
      return mod;
    }

    it('falls back to default max session cap (50) when VITE_ERROR_REPORTING_MAX_EVENTS is NaN or blank', async () => {
      const fetchMock = jest.fn().mockResolvedValue({ ok: true });
      g.fetch = fetchMock;

      const { reportClientError } = loadReporter({ VITE_ERROR_REPORTING_MAX_EVENTS: '   ' });
      await reportClientError(new Error('blank max events should still report'));
      expect(fetchMock).toHaveBeenCalledTimes(1);

      fetchMock.mockClear();
      const modNaN = loadReporter({ VITE_ERROR_REPORTING_MAX_EVENTS: 'not-a-number' });
      for (let i = 0; i < 60; i++) {
        await modNaN.reportClientError(new Error(`err-${i}`));
      }
      expect(fetchMock).toHaveBeenCalledTimes(50);
    });

    it('serializes circular context safely instead of dropping the error report', async () => {
      const fetchMock = jest.fn().mockResolvedValue({ ok: true });
      g.fetch = fetchMock;
      const { reportClientError } = loadReporter({});

      const circularCtx: Record<string, unknown> = { type: 'render_error' };
      circularCtx.self = circularCtx;

      await reportClientError(new Error('boom'), circularCtx);
      expect(fetchMock).toHaveBeenCalledTimes(1);
      const body = JSON.parse((fetchMock.mock.calls[0][1] as { body: string }).body);
      expect(body.message).toBe('boom');
    });

    it('falls back to defaultMessage when extracted error message is empty or whitespace-only', () => {
      expect(
        extractErrorMessage({ response: { data: { error: { message: '   ' } } } }, 'Fallback')
      ).toBe('Fallback');
      expect(extractErrorMessage({ message: '' }, 'Fallback')).toBe('Fallback');
      expect(extractErrorMessage('   ', 'Fallback')).toBe('Fallback');
    });
  });

  describe('rulesUxTelemetry.ts', () => {
    it('treats case-insensitive FALSE / whitespace 0 as disabled and whitespace sample rate as default 1', async () => {
      const postMock = jest.fn().mockResolvedValue({ data: {} });
      let mod!: TelemetryModule;

      g.__VITE_ENV__ = {
        ...(origViteEnv || {}),
        VITE_RULES_UX_TELEMETRY_ENABLED: ' FALSE ',
        VITE_RULES_UX_HELP_OPEN_SAMPLE_RATE: '   ',
      };
      jest.isolateModules(() => {
        jest.doMock('../../src/client/services/api', () => ({
          __esModule: true,
          default: { post: postMock },
        }));
        mod = require('../../src/client/utils/rulesUxTelemetry');
      });

      await mod.sendRulesUxEvent({ type: 'help_open', boardType: 'square8', numPlayers: 2 });
      expect(postMock).not.toHaveBeenCalled();

      // Whitespace sample rate must default to 1 (emit), not 0 (drop all)
      g.__VITE_ENV__ = {
        ...(origViteEnv || {}),
        VITE_RULES_UX_TELEMETRY_ENABLED: 'true',
        VITE_RULES_UX_HELP_OPEN_SAMPLE_RATE: '   ',
      };
      jest.isolateModules(() => {
        jest.doMock('../../src/client/services/api', () => ({
          __esModule: true,
          default: { post: postMock },
        }));
        mod = require('../../src/client/utils/rulesUxTelemetry');
      });

      await mod.sendRulesUxEvent({ type: 'help_open', boardType: 'square8', numPlayers: 2 });
      expect(postMock).toHaveBeenCalledTimes(1);
    });
  });

  describe('freezeDebugger.ts', () => {
    it('does not throw in clearData() when localStorage.removeItem throws SecurityError', () => {
      jest.spyOn(Storage.prototype, 'removeItem').mockImplementation(() => {
        throw new Error('SecurityError: storage blocked');
      });
      jest.spyOn(console, 'log').mockImplementation(() => undefined);

      expect(() => FreezeDebugger.clearData()).not.toThrow();
    });

    it('returns empty array cleanly in getHistory() when stored JSON lacks a states array', () => {
      jest.spyOn(Storage.prototype, 'getItem').mockReturnValue('{"notStates":123}');
      const errSpy = jest.spyOn(console, 'error').mockImplementation(() => undefined);

      expect(FreezeDebugger.getHistory()).toEqual([]);
      expect(errSpy).not.toHaveBeenCalled();
    });
  });
});
