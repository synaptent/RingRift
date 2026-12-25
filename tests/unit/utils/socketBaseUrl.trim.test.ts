import { getSocketBaseUrl } from '../../../src/client/utils/socketBaseUrl';

describe('getSocketBaseUrl VITE_WS_URL trimming regression', () => {
  const runtime = globalThis as typeof globalThis & {
    __VITE_ENV__?: Record<string, string | undefined>;
  };
  const savedViteEnv = runtime.__VITE_ENV__;

  afterEach(() => {
    if (savedViteEnv === undefined) {
      delete runtime.__VITE_ENV__;
    } else {
      runtime.__VITE_ENV__ = savedViteEnv;
    }
  });

  it('ignores whitespace-only VITE_WS_URL and trims whitespace and trailing slashes', () => {
    runtime.__VITE_ENV__ = {
      VITE_WS_URL: '   \t  ',
      VITE_API_URL: 'https://api.ringrift.app/v2/api/',
    };
    expect(getSocketBaseUrl()).toBe('https://api.ringrift.app');

    runtime.__VITE_ENV__ = {
      VITE_WS_URL: '  https://ws.ringrift.app///  ',
      VITE_API_URL: undefined,
    };
    expect(getSocketBaseUrl()).toBe('https://ws.ringrift.app');
  });

  it('still throws on a malformed VITE_API_URL so configuration errors surface', () => {
    runtime.__VITE_ENV__ = {
      VITE_WS_URL: undefined,
      VITE_API_URL: 'http://[::bad-host',
    };
    expect(() => getSocketBaseUrl()).toThrow();
  });
});
