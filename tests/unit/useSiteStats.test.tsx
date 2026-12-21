/**
 * Unit tests for useSiteStats.
 *
 * `fetch` and `apiPath` are replaced; timers are fake. The hook itself is real.
 *
 * @jest-environment jsdom
 */

import React from 'react';
import { act, renderHook } from '@testing-library/react';
import { apiPath } from '../../src/client/utils/apiBase';
import { useSiteStats } from '../../src/client/hooks/useSiteStats';

// apiPath is mocked so the URL is a literal this file chooses; the real one depends on
// VITE_API_URL and would make the expected URL depend on the environment.
jest.mock('../../src/client/utils/apiBase', () => ({
  apiPath: jest.fn((path: string) => `https://stats.test/mock-api${path}`),
}));

const URL = 'https://stats.test/mock-api/stats';
const POLL_MS = 60_000;

type JsonMock = jest.Mock<Promise<unknown>, []>;
type FakeResponse = { ok: boolean; json: JsonMock };

const okResponse = (body: unknown): FakeResponse => ({
  ok: true,
  json: jest.fn(async () => body),
});

type Deferred<T> = {
  promise: Promise<T>;
  resolve: (value: T) => void;
};

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

const flush = () =>
  act(async () => {
    await jest.advanceTimersByTimeAsync(0);
  });

const advance = (ms: number) =>
  act(async () => {
    await jest.advanceTimersByTimeAsync(ms);
  });

const FULL = { playersOnline: 7, activeGames: 3, gamesPlayed: 1234 };

let fetchMock: jest.Mock;
let originalFetch: typeof globalThis.fetch | undefined;
let consoleSpies: jest.SpyInstance[];
// Console calls are recorded here by the spies' implementations. Call counts on the spies
// themselves are not used: tests/setup-core.ts:100-102 registers a global afterEach that calls
// jest.clearAllMocks(), and a spy's mock.calls would already be cleared when this file's
// afterEach runs.
let consoleCalls: string[];

beforeEach(() => {
  jest.useFakeTimers();
  originalFetch = globalThis.fetch;
  fetchMock = jest.fn();
  // Cast: a jest.fn stands in for fetch; only `ok` and `json` are read by the hook.
  globalThis.fetch = fetchMock as unknown as typeof globalThis.fetch;
  (apiPath as jest.Mock).mockClear();
  consoleCalls = [];
  consoleSpies = (['log', 'info', 'warn', 'error', 'debug'] as const).map((m) =>
    jest.spyOn(console, m).mockImplementation((...args: unknown[]) => {
      consoleCalls.push(`${m}: ${args.map(String).join(' ')}`);
    })
  );
});

afterEach(() => {
  consoleSpies.forEach((spy) => spy.mockRestore());
  jest.clearAllTimers();
  jest.useRealTimers();
  if (originalFetch === undefined) {
    // Cast: `fetch` is not optional on the global type; this undoes the assignment above.
    delete (globalThis as { fetch?: unknown }).fetch;
  } else {
    globalThis.fetch = originalFetch;
  }
  expect(consoleCalls).toEqual([]);
});

async function mountWith(body: unknown) {
  fetchMock.mockResolvedValue(okResponse(body));
  const view = renderHook(() => useSiteStats());
  await flush();
  return view;
}

describe('useSiteStats', () => {
  it('returns null before the first response arrives', () => {
    fetchMock.mockReturnValue(new Promise(() => undefined));
    const { result } = renderHook(() => useSiteStats());
    expect(result.current).toBeNull();
  });

  it('returns exactly the three numbers of the first response', async () => {
    const { result } = await mountWith(FULL);
    expect(result.current).toEqual({ playersOnline: 7, activeGames: 3, gamesPlayed: 1234 });
  });

  it('asks apiPath for /stats and fetches the URL it returns', async () => {
    await mountWith(FULL);
    expect(apiPath).toHaveBeenCalledTimes(1);
    expect(apiPath).toHaveBeenCalledWith('/stats');
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledWith(URL, { signal: expect.any(AbortSignal) });
  });

  describe('field handling', () => {
    it('waits for usable stats on an empty object', async () => {
      const { result } = await mountWith({});
      expect(result.current).toBeNull();
    });

    it('turns a missing playersOnline into 0', async () => {
      const { result } = await mountWith({ activeGames: 3, gamesPlayed: 1234 });
      expect(result.current).toEqual({ playersOnline: 0, activeGames: 3, gamesPlayed: 1234 });
    });

    it('turns a missing activeGames into 0', async () => {
      const { result } = await mountWith({ playersOnline: 7, gamesPlayed: 1234 });
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 0, gamesPlayed: 1234 });
    });

    it('turns a missing gamesPlayed into 0', async () => {
      const { result } = await mountWith({ playersOnline: 7, activeGames: 3 });
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 3, gamesPlayed: 0 });
    });

    it('waits for usable stats on all-null fields', async () => {
      const { result } = await mountWith({
        playersOnline: null,
        activeGames: null,
        gamesPlayed: null,
      });
      expect(result.current).toBeNull();
    });

    it('keeps a playersOnline of 0 next to non-zero fields', async () => {
      const { result } = await mountWith({ playersOnline: 0, activeGames: 3, gamesPlayed: 1234 });
      expect(result.current).toEqual({ playersOnline: 0, activeGames: 3, gamesPlayed: 1234 });
    });

    it('keeps an activeGames and gamesPlayed of 0 next to a non-zero playersOnline', async () => {
      const { result } = await mountWith({ playersOnline: 7, activeGames: 0, gamesPlayed: 0 });
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 0, gamesPlayed: 0 });
    });

    it('rejects numeric strings as counts', async () => {
      const { result } = await mountWith({
        playersOnline: '7',
        activeGames: '3',
        gamesPlayed: '1234',
      });
      expect(result.current).toBeNull();
    });

    it('defaults an empty-string playersOnline to 0 on a valid partial response', async () => {
      const { result } = await mountWith({ playersOnline: '', activeGames: 3, gamesPlayed: 1234 });
      expect(result.current).toEqual({ playersOnline: 0, activeGames: 3, gamesPlayed: 1234 });
    });

    it('defaults a boolean activeGames to 0 on a valid partial response', async () => {
      const { result } = await mountWith({
        playersOnline: 7,
        activeGames: false,
        gamesPlayed: 1234,
      });
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 0, gamesPlayed: 1234 });
    });

    it('defaults a NaN gamesPlayed to 0 on a valid partial response', async () => {
      const { result } = await mountWith({ playersOnline: 7, activeGames: 3, gamesPlayed: NaN });
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 3, gamesPlayed: 0 });
    });

    it('drops extra fields', async () => {
      const { result } = await mountWith({ ...FULL, uptime: 99, region: 'eu' });
      expect(Object.keys(result.current ?? {})).toEqual([
        'playersOnline',
        'activeGames',
        'gamesPlayed',
      ]);
    });

    it('stays null when json() resolves to null', async () => {
      const { result } = await mountWith(null);
      expect(result.current).toBeNull();
      expect(consoleCalls).toEqual([]);
    });
  });

  describe('malformed stats', () => {
    const invalid = [
      '7',
      '',
      true,
      false,
      NaN,
      Infinity,
      -1,
      1.5,
      [5],
      {},
      Number.MAX_SAFE_INTEGER + 1,
    ];

    it.each(['playersOnline', 'activeGames', 'gamesPlayed'] as const)(
      'accepts other counts but keeps the last valid %s',
      async (field) => {
        const { result } = await mountWith(FULL);
        for (const [index, value] of invalid.entries()) {
          const next = { playersOnline: index, activeGames: index + 1, gamesPlayed: index + 2000 };
          fetchMock.mockResolvedValueOnce(okResponse({ ...next, [field]: value }));
          await advance(POLL_MS);
          expect(result.current).toEqual({ ...next, [field]: FULL[field] });
        }
      }
    );

    it.each(
      [{}, [], null, 'x', 42, { playersOnline: -1, activeGames: null, gamesPlayed: '100' }].map(
        (body) => ({ body })
      )
    )('ignores a poll with no usable counts ($body)', async ({ body }) => {
      const { result } = await mountWith(FULL);
      fetchMock.mockResolvedValueOnce(okResponse(body));
      await advance(POLL_MS);
      expect(result.current).toEqual(FULL);
    });

    it('keeps an earlier valid response eligible after a newer invalid one', async () => {
      const first = deferred<FakeResponse>();
      fetchMock
        .mockReturnValueOnce(first.promise)
        .mockResolvedValueOnce(okResponse({ playersOnline: 'oops' }));
      const { result } = renderHook(() => useSiteStats());
      await advance(POLL_MS);
      expect(result.current).toBeNull();
      first.resolve(okResponse(FULL));
      await flush();
      expect(result.current).toEqual(FULL);
    });

    it('updates only the supplied count including a valid zero', async () => {
      const { result } = await mountWith(FULL);
      fetchMock.mockResolvedValueOnce(okResponse({ playersOnline: 0 }));
      await advance(POLL_MS);
      expect(result.current).toEqual({ ...FULL, playersOnline: 0 });
    });
  });

  describe('failures', () => {
    it('stays null when the response is not ok, and does not call json', async () => {
      const response: FakeResponse = { ok: false, json: jest.fn(async () => FULL) };
      fetchMock.mockResolvedValue(response);
      const { result } = renderHook(() => useSiteStats());
      await flush();
      expect(result.current).toBeNull();
      expect(response.json).not.toHaveBeenCalled();
    });

    it('sets the value on a later successful poll after a not-ok one', async () => {
      const bad: FakeResponse = { ok: false, json: jest.fn(async () => FULL) };
      fetchMock.mockResolvedValueOnce(bad).mockResolvedValueOnce(okResponse(FULL));
      const { result } = renderHook(() => useSiteStats());
      await flush();
      expect(result.current).toBeNull();
      await advance(POLL_MS);
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 3, gamesPlayed: 1234 });
      expect(bad.json).not.toHaveBeenCalled();
    });

    it('stays null when fetch rejects, without console output', async () => {
      fetchMock.mockRejectedValue(new Error('network down'));
      const { result } = renderHook(() => useSiteStats());
      await flush();
      expect(result.current).toBeNull();
      expect(fetchMock).toHaveBeenCalledTimes(1);
      expect(consoleCalls).toEqual([]);
    });

    it('stays null when json() rejects, without console output', async () => {
      const response: FakeResponse = {
        ok: true,
        json: jest.fn(async () => {
          throw new Error('bad body');
        }),
      };
      fetchMock.mockResolvedValue(response);
      const { result } = renderHook(() => useSiteStats());
      await flush();
      expect(result.current).toBeNull();
      expect(response.json).toHaveBeenCalledTimes(1);
      expect(consoleCalls).toEqual([]);
    });

    it('sets the value on a later successful poll after a rejected fetch', async () => {
      fetchMock
        .mockRejectedValueOnce(new Error('network down'))
        .mockResolvedValueOnce(okResponse(FULL));
      const { result } = renderHook(() => useSiteStats());
      await flush();
      expect(result.current).toBeNull();
      await advance(POLL_MS);
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 3, gamesPlayed: 1234 });
    });

    it('keeps the previous value when a later fetch rejects', async () => {
      fetchMock
        .mockResolvedValueOnce(okResponse(FULL))
        .mockRejectedValueOnce(new Error('network down'));
      const { result } = renderHook(() => useSiteStats());
      await flush();
      await advance(POLL_MS);
      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 3, gamesPlayed: 1234 });
    });

    it('keeps the previous value when a later response is not ok', async () => {
      const bad: FakeResponse = { ok: false, json: jest.fn(async () => ({})) };
      fetchMock.mockResolvedValueOnce(okResponse(FULL)).mockResolvedValueOnce(bad);
      const { result } = renderHook(() => useSiteStats());
      await flush();
      await advance(POLL_MS);
      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 3, gamesPlayed: 1234 });
    });

    it('keeps the previous value when a later json() rejects', async () => {
      const bad: FakeResponse = {
        ok: true,
        json: jest.fn(async () => {
          throw new Error('bad body');
        }),
      };
      fetchMock.mockResolvedValueOnce(okResponse(FULL)).mockResolvedValueOnce(bad);
      const { result } = renderHook(() => useSiteStats());
      await flush();
      await advance(POLL_MS);
      expect(bad.json).toHaveBeenCalledTimes(1);
      expect(result.current).toEqual({ playersOnline: 7, activeGames: 3, gamesPlayed: 1234 });
    });
  });

  describe('polling', () => {
    it('fetches once on mount', async () => {
      await mountWith(FULL);
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });

    it('does not fetch again at 59 999 ms', async () => {
      await mountWith(FULL);
      await advance(POLL_MS - 1);
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });

    it('fetches a second time at 60 000 ms and a third at 120 000 ms, each with the same URL', async () => {
      await mountWith(FULL);
      await advance(POLL_MS);
      expect(fetchMock).toHaveBeenCalledTimes(2);
      await advance(POLL_MS - 1);
      expect(fetchMock).toHaveBeenCalledTimes(2);
      await advance(1);
      expect(fetchMock).toHaveBeenCalledTimes(3);
      expect(fetchMock.mock.calls).toEqual(
        [URL, URL, URL].map((url) => [url, { signal: expect.any(AbortSignal) }])
      );
    });

    it('shows the value of each new poll', async () => {
      fetchMock
        .mockResolvedValueOnce(okResponse(FULL))
        .mockResolvedValueOnce(okResponse({ playersOnline: 8, activeGames: 4, gamesPlayed: 1300 }));
      const { result } = renderHook(() => useSiteStats());
      await flush();
      await advance(POLL_MS);
      expect(result.current).toEqual({ playersOnline: 8, activeGames: 4, gamesPlayed: 1300 });
    });

    it('ignores an earlier poll that finishes after a newer success', async () => {
      const first = deferred<FakeResponse>();
      const second = deferred<FakeResponse>();
      fetchMock.mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
      const { result } = renderHook(() => useSiteStats());
      await advance(POLL_MS);
      expect(fetchMock).toHaveBeenCalledTimes(2);
      await act(async () => {
        second.resolve(okResponse({ playersOnline: 22, activeGames: 23, gamesPlayed: 24 }));
        await jest.advanceTimersByTimeAsync(0);
      });
      expect(result.current).toEqual({ playersOnline: 22, activeGames: 23, gamesPlayed: 24 });
      await act(async () => {
        first.resolve(okResponse({ playersOnline: 11, activeGames: 12, gamesPlayed: 13 }));
        await jest.advanceTimersByTimeAsync(0);
      });
      expect(result.current).toEqual({ playersOnline: 22, activeGames: 23, gamesPlayed: 24 });
    });

    it('keeps the first successful response when the next request fails', async () => {
      const first = deferred<FakeResponse>();
      fetchMock.mockReturnValueOnce(first.promise).mockRejectedValueOnce(new Error('offline'));
      const { result } = renderHook(() => useSiteStats());
      await advance(POLL_MS);
      expect(result.current).toBeNull();
      first.resolve(okResponse(FULL));
      await flush();
      expect(result.current).toEqual(FULL);
    });
  });

  describe('slow polls', () => {
    const signals = () =>
      fetchMock.mock.calls.map(([, options]) => options?.signal as AbortSignal | undefined);

    it.each(['request', 'body'])(
      'limits pending %s reads to the two most recent polls',
      async (stage) => {
        const stalled = new Promise<never>(() => {});
        if (stage === 'body') fetchMock.mockResolvedValue({ ok: true, json: () => stalled });
        else fetchMock.mockReturnValue(stalled);
        renderHook(useSiteStats);
        const active: number[] = [];
        for (let i = 0; i < 6; i++) {
          await advance(i === 0 ? 0 : POLL_MS);
          active.push(signals().filter((signal) => !signal?.aborted).length);
        }
        expect(fetchMock).toHaveBeenCalledTimes(6);
        expect(active).toEqual([1, 2, 2, 2, 2, 2]);
        expect(signals().map((signal) => signal?.aborted)).toEqual([
          true,
          true,
          true,
          true,
          false,
          false,
        ]);
      }
    );

    it('cancels both stalled reads when leaving the page', async () => {
      fetchMock.mockReturnValue(new Promise(() => {}));
      const view = renderHook(useSiteStats);
      await advance(POLL_MS);
      view.unmount();
      await advance(POLL_MS * 2);
      expect(signals().map((signal) => signal?.aborted)).toEqual([true, true]);
    });

    it('discards a retired body even without a newer success and recovers on schedule', async () => {
      const first = deferred<unknown>();
      fetchMock
        .mockResolvedValueOnce({ ok: true, json: () => first.promise })
        .mockReturnValueOnce(new Promise(() => {}))
        .mockResolvedValueOnce(okResponse({}))
        .mockResolvedValueOnce(okResponse(FULL));
      const { result } = renderHook(useSiteStats);
      await advance(POLL_MS * 2);
      first.resolve({ gamesPlayed: 99 });
      await flush();
      expect(result.current).toBeNull();
      await advance(POLL_MS);
      expect(result.current).toEqual(FULL);
    });

    it('does not abort completed requests when polling or unmounting', async () => {
      fetchMock
        .mockResolvedValueOnce(okResponse(FULL))
        .mockResolvedValueOnce({ ok: false })
        .mockRejectedValueOnce(new Error('offline'))
        .mockResolvedValueOnce({
          ok: true,
          json: async () => {
            throw new Error('bad JSON');
          },
        });
      const { result, unmount } = renderHook(useSiteStats);
      await advance(POLL_MS * 3);
      unmount();
      expect(result.current).toEqual(FULL);
      expect(signals().map((signal) => signal?.aborted)).toEqual([false, false, false, false]);
    });
  });

  describe('unmount', () => {
    // These two tests wrap the state setter that the hook gets from React.useState, because
    // setting state on an unmounted component prints nothing in this React version, so the
    // rendered result alone cannot show whether the hook tried to.
    const trackSetters = () => {
      const realUseState = React.useState;
      const setters: jest.Mock[] = [];
      const spy = jest.spyOn(React, 'useState').mockImplementation(((initial: unknown) => {
        const [value, set] = realUseState(initial);
        const tracked = jest.fn(set);
        setters.push(tracked);
        return [value, tracked];
        // Cast: the overloaded useState signature cannot be satisfied by a plain wrapper.
      }) as unknown as typeof React.useState);
      return { setters, spy };
    };
    const totalSetterCalls = (setters: jest.Mock[]) =>
      setters.reduce((sum, setter) => sum + setter.mock.calls.length, 0);

    it('control: a response while mounted calls the state setter once with the stats', async () => {
      const { setters, spy } = trackSetters();
      try {
        await mountWith(FULL);
        expect(totalSetterCalls(setters)).toBe(1);
        expect(setters.flatMap((s) => s.mock.calls)).toEqual([
          [{ playersOnline: 7, activeGames: 3, gamesPlayed: 1234 }],
        ]);
      } finally {
        spy.mockRestore();
      }
    });

    it('does not call the state setter for a response that resolves after unmount', async () => {
      const { setters, spy } = trackSetters();
      try {
        const pending = deferred<FakeResponse>();
        fetchMock.mockReturnValueOnce(pending.promise);
        const { unmount } = renderHook(() => useSiteStats());
        unmount();
        await act(async () => {
          pending.resolve(okResponse(FULL));
          await jest.advanceTimersByTimeAsync(0);
        });
        expect(totalSetterCalls(setters)).toBe(0);
      } finally {
        spy.mockRestore();
      }
    });

    it('clears the interval: no fetch after a further 120 s', async () => {
      const { unmount } = await mountWith(FULL);
      unmount();
      await advance(POLL_MS);
      await advance(POLL_MS);
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });

    it('does not set state for a response that resolves after unmount, but still calls json', async () => {
      const pending = deferred<FakeResponse>();
      fetchMock.mockReturnValueOnce(pending.promise);
      const { result, unmount } = renderHook(() => useSiteStats());
      unmount();
      const response = okResponse(FULL);
      await act(async () => {
        pending.resolve(response);
        await jest.advanceTimersByTimeAsync(0);
      });
      expect(response.json).toHaveBeenCalledTimes(1);
      expect(result.current).toBeNull();
    });
  });

  describe('re-render', () => {
    it('does not fetch again on a re-render with no change', async () => {
      const { rerender } = await mountWith(FULL);
      rerender();
      await flush();
      expect(fetchMock).toHaveBeenCalledTimes(1);
    });

    it('does not restart the interval timer on a re-render', async () => {
      const { rerender } = await mountWith(FULL);
      await advance(POLL_MS - 1);
      rerender();
      await advance(1);
      expect(fetchMock).toHaveBeenCalledTimes(2);
    });
  });
});
