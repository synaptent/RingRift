import { apiPath, configuredApiBase } from '../../src/client/utils/apiBase';

type ViteEnv = Record<string, string | undefined>;
type GlobalWithViteEnv = typeof globalThis & { __VITE_ENV__?: ViteEnv };

const g = globalThis as GlobalWithViteEnv;

describe('apiBase', () => {
  let savedViteEnv: ViteEnv | undefined;
  let savedProcessEnv: string | undefined;

  beforeEach(() => {
    savedViteEnv = g.__VITE_ENV__;
    savedProcessEnv = process.env.VITE_API_URL;
    g.__VITE_ENV__ = {};
    delete process.env.VITE_API_URL;
  });

  afterEach(() => {
    g.__VITE_ENV__ = savedViteEnv;
    if (savedProcessEnv === undefined) {
      delete process.env.VITE_API_URL;
    } else {
      process.env.VITE_API_URL = savedProcessEnv;
    }
  });

  describe('configuredApiBase', () => {
    it('returns undefined when neither source sets VITE_API_URL', () => {
      expect(configuredApiBase()).toBeUndefined();
    });

    it('reads the value from the client env', () => {
      g.__VITE_ENV__ = { VITE_API_URL: 'https://a.example/api' };
      expect(configuredApiBase()).toBe('https://a.example/api');
    });

    it('falls back to process.env when the client env has no value', () => {
      process.env.VITE_API_URL = 'https://p.example/api';
      expect(configuredApiBase()).toBe('https://p.example/api');
    });

    it('prefers the client env over process.env when both are set', () => {
      g.__VITE_ENV__ = { VITE_API_URL: 'https://a.example/api' };
      process.env.VITE_API_URL = 'https://p.example/api';
      expect(configuredApiBase()).toBe('https://a.example/api');
    });

    it('falls back to process.env when the client env value is explicitly undefined', () => {
      g.__VITE_ENV__ = { VITE_API_URL: undefined };
      process.env.VITE_API_URL = 'https://p.example/api';
      expect(configuredApiBase()).toBe('https://p.example/api');
    });

    // NOTE(owner): src/client/utils/apiBase.ts:6 uses `??`, so an empty
    // VITE_API_URL in the client env hides a real one in process.env and the
    // result is undefined (default /api). Whether that is intended is not established.
    it('does not consult process.env when the client env value is an empty string', () => {
      // `??` only falls through on null/undefined, so an empty client value
      // masks a real process.env value.
      g.__VITE_ENV__ = { VITE_API_URL: '' };
      process.env.VITE_API_URL = 'https://p.example/api';
      expect(configuredApiBase()).toBeUndefined();
    });

    it('does not consult process.env when the client env value is whitespace only', () => {
      g.__VITE_ENV__ = { VITE_API_URL: '   ' };
      process.env.VITE_API_URL = 'https://p.example/api';
      expect(configuredApiBase()).toBeUndefined();
    });

    it('trims surrounding whitespace', () => {
      g.__VITE_ENV__ = { VITE_API_URL: '  https://a.example/api  ' };
      expect(configuredApiBase()).toBe('https://a.example/api');
    });

    it('trims whitespace from the process.env value too', () => {
      process.env.VITE_API_URL = '\t https://p.example/api \n';
      expect(configuredApiBase()).toBe('https://p.example/api');
    });

    it('removes one trailing slash', () => {
      g.__VITE_ENV__ = { VITE_API_URL: 'https://a.example/api/' };
      expect(configuredApiBase()).toBe('https://a.example/api');
    });

    it('removes several trailing slashes', () => {
      g.__VITE_ENV__ = { VITE_API_URL: 'https://a.example/api///' };
      expect(configuredApiBase()).toBe('https://a.example/api');
    });

    it('removes trailing slashes that were exposed by trimming', () => {
      g.__VITE_ENV__ = { VITE_API_URL: ' https://a.example/api// ' };
      expect(configuredApiBase()).toBe('https://a.example/api');
    });

    it('keeps slashes that are not trailing', () => {
      g.__VITE_ENV__ = { VITE_API_URL: 'https://a.example//v1/api' };
      expect(configuredApiBase()).toBe('https://a.example//v1/api');
    });

    it('returns undefined for an empty string in process.env', () => {
      process.env.VITE_API_URL = '';
      expect(configuredApiBase()).toBeUndefined();
    });

    it('returns undefined for whitespace only in process.env', () => {
      process.env.VITE_API_URL = '  \t ';
      expect(configuredApiBase()).toBeUndefined();
    });

    // NOTE(owner): src/client/utils/apiBase.ts:6-7 strips the slashes before the
    // return, so '/' gives '' (falsy but not undefined). apiPath then skips its
    // '/api' default (`??` at line 12), giving '/x'. Whether that is intended is not established.
    it('returns an empty string, not undefined, for a base that is a single slash', () => {
      g.__VITE_ENV__ = { VITE_API_URL: '/' };
      expect(configuredApiBase()).toBe('');
    });

    it('returns an empty string for a base that is only slashes', () => {
      g.__VITE_ENV__ = { VITE_API_URL: '///' };
      expect(configuredApiBase()).toBe('');
    });
  });

  describe('apiPath', () => {
    it('defaults to /api when no base is configured', () => {
      expect(apiPath('/x')).toBe('/api/x');
    });

    it('defaults to /api when the configured base is whitespace only', () => {
      g.__VITE_ENV__ = { VITE_API_URL: '   ' };
      expect(apiPath('/x')).toBe('/api/x');
    });

    it('appends the path to the configured base', () => {
      g.__VITE_ENV__ = { VITE_API_URL: 'https://a.example/api' };
      expect(apiPath('/x')).toBe('https://a.example/api/x');
    });

    it('does not double the slash when the base ends with slashes', () => {
      g.__VITE_ENV__ = { VITE_API_URL: 'https://a.example/api//' };
      expect(apiPath('/x/y')).toBe('https://a.example/api/x/y');
    });

    it('uses the process.env base when the client env has none', () => {
      process.env.VITE_API_URL = 'https://p.example/v2';
      expect(apiPath('/x')).toBe('https://p.example/v2/x');
    });

    it('returns just the path, without the /api default, when the base is only slashes', () => {
      g.__VITE_ENV__ = { VITE_API_URL: '///' };
      expect(apiPath('/x')).toBe('/x');
    });
  });
});
