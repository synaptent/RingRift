/** @jest-environment jsdom */
import { getApiBaseUrl } from '../../../src/client/services/api';
import { getSocketBaseUrl } from '../../../src/client/utils/socketBaseUrl';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { tryRequestSandboxAIMove } from '../../../src/client/sandbox/sandboxServiceMove';
import type { SerializedGameState } from '../../../src/shared/engine/contracts/serialization';

const runtime = globalThis as typeof globalThis & {
  __VITE_ENV__?: Record<string, string | undefined>;
};
const before = runtime.__VITE_ENV__;
const priorFetch = globalThis.fetch;

afterEach(() => {
  if (before) runtime.__VITE_ENV__ = before;
  else delete runtime.__VITE_ENV__;
  globalThis.fetch = priorFetch;
});

test.each([
  { configured: 'https://api.example.invalid/rr/api/', base: 'https://api.example.invalid/rr/api' },
  { configured: '/other/api/', base: '/other/api' },
  { configured: undefined, base: '/api' },
])(
  'opponent preflight and actual search use the game API at $base',
  async ({ configured, base }) => {
    runtime.__VITE_ENV__ = { VITE_API_URL: configured };
    const stub = jest
      .fn()
      .mockResolvedValueOnce({
        ok: true,
        json: async () => ({
          tiers: [{ board_type: 'hex8', num_players: 2, difficulty: 7, availability: 'available' }],
        }),
      })
      .mockResolvedValue({ ok: false });
    globalThis.fetch = stub;
    expect(getApiBaseUrl()).toBe(configured ? base : window.location.origin + '/api');
    expect(await checkOpponents('hex8', 2, [7])).toBe('service');
    await tryRequestSandboxAIMove({
      state: {} as SerializedGameState,
      difficulty: 7,
      playerNumber: 1,
    });
    expect(stub.mock.calls.map((c) => c[0])).toEqual([
      base + '/games/sandbox/ai/ladder/health?boardType=hex8&numPlayers=2&difficulty=7',
      base + '/games/sandbox/ai/move',
    ]);
  }
);

test.each([
  ['https://gameapi', 'https://gameapi'],
  ['https://api.example.invalid/v2/api/', 'https://api.example.invalid'],
  ['/v2/api/', window.location.origin],
])(
  'derive the socket origin without stripping hostname characters from %s',
  (configured, origin) => {
    runtime.__VITE_ENV__ = { VITE_API_URL: configured };
    expect(getSocketBaseUrl()).toBe(origin);
  }
);
