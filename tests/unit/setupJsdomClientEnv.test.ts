import api from '../../src/client/services/api';
import { sendRulesUxEvent } from '../../src/client/utils/rulesUxTelemetry';
import { getClientEnv } from '../../src/client/utils/clientEnv';

jest.mock('../../src/client/services/api', () => ({
  __esModule: true,
  default: { post: jest.fn().mockResolvedValue({}) },
}));

const event = {
  type: 'rules_undo_churn',
  boardType: 'square8',
  numPlayers: 2,
  undoStreak: 4,
} as const;

describe('jsdom client environment setup', () => {
  const client = globalThis as typeof globalThis & {
    __VITE_ENV__?: Record<string, unknown>;
    importMeta?: { env: Record<string, unknown> };
  };
  const defaults = {
    MODE: 'test',
    DEV: false,
    PROD: false,
    SSR: false,
    VITE_WS_URL: 'http://localhost:3000',
  };
  const originals = [
    '__VITE_ENV__',
    'importMeta',
    'WebSocket',
    'MessageChannel',
    'structuredClone',
  ].map((key) => [key, Object.getOwnPropertyDescriptor(globalThis, key)] as const);

  beforeEach(() => {
    jest.clearAllMocks();
    jest.replaceProperty(process, 'env', { ...process.env });
  });

  afterEach(() => {
    jest.restoreAllMocks();
    for (const [key, descriptor] of originals) {
      if (descriptor) Object.defineProperty(globalThis, key, descriptor);
      else Reflect.deleteProperty(globalThis, key);
    }
  });

  function loadSetup() {
    jest.isolateModules(() => {
      jest.requireActual('../setup-jsdom');
    });
    expect(client.importMeta?.env).toBe(getClientEnv());
  }

  it('honors a telemetry opt-out before the first event without mutating caller settings', async () => {
    const supplied = Object.freeze({ VITE_RULES_UX_TELEMETRY_ENABLED: 'false' });
    client.__VITE_ENV__ = supplied;
    loadSetup();

    await sendRulesUxEvent(event);
    expect(api.post).not.toHaveBeenCalled();
    expect(getClientEnv()).toEqual({ ...defaults, ...supplied });
    expect(getClientEnv()).not.toBe(supplied);
    expect(supplied).toEqual({ VITE_RULES_UX_TELEMETRY_ENABLED: 'false' });
  });

  it('lets the caller override an existing default', () => {
    client.__VITE_ENV__ = { VITE_WS_URL: 'wss://socket.example' };
    loadSetup();
    expect(getClientEnv()).toEqual({ ...defaults, VITE_WS_URL: 'wss://socket.example' });
  });

  it('keeps the usual defaults and sends events without an override', async () => {
    delete client.__VITE_ENV__;
    loadSetup();
    expect(getClientEnv()).toEqual(defaults);
    await sendRulesUxEvent(event);
    expect(api.post).toHaveBeenCalledTimes(1);
  });
});
