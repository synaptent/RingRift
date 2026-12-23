/**
 * Safety & correctness regression tests for PythonRulesClient,
 * ClockManager, and filteredLeaderboard.
 */

interface MockSqlTag {
  strings: readonly string[];
  values: unknown[];
}

const makeSql = (strings: TemplateStringsArray, ...rawValues: unknown[]): MockSqlTag => {
  const flattened: unknown[] = [];
  for (const val of rawValues) {
    if (val && typeof val === 'object' && 'strings' in val && 'values' in val) {
      flattened.push(...(val as MockSqlTag).values);
    } else {
      flattened.push(val);
    }
  }
  return { strings, values: flattened };
};

jest.mock('@prisma/client', () => ({
  Prisma: {
    sql: makeSql,
    empty: { strings: [''], values: [] },
  },
}));

const mockLogger = {
  info: jest.fn(),
  warn: jest.fn(),
  error: jest.fn(),
  debug: jest.fn(),
};
jest.mock('../../src/server/utils/logger', () => ({
  logger: mockLogger,
}));

const mockRecordRulesError = jest.fn();
jest.mock('../../src/server/services/MetricsService', () => ({
  getMetricsService: jest.fn(() => ({
    recordRulesError: mockRecordRulesError,
  })),
}));

const mockAxiosPost = jest.fn();
jest.mock('axios', () => ({
  create: jest.fn(() => ({
    post: mockAxiosPost,
  })),
}));

import { PythonRulesClient } from '../../src/server/services/PythonRulesClient';
import { ClockManager } from '../../src/server/game/managers/ClockManager';
import { filteredLeaderboard } from '../../src/server/services/filteredLeaderboard';
import type { GameState, Move } from '../../src/shared/types/game';

describe('PythonRulesClient safety invariants', () => {
  const mockState = {
    board: { cells: [] },
    players: [],
    currentPlayer: 1,
    gameStatus: 'active',
    turnNumber: 1,
  } as unknown as GameState;
  const mockMove = { type: 'place_ring', player: 1 } as unknown as Move;

  beforeEach(() => {
    jest.clearAllMocks();
  });

  it('rejects malformed non-object or non-boolean valid responses and records internal error metric', async () => {
    mockAxiosPost.mockResolvedValueOnce({ data: { detail: 'upstream proxy html' } });
    const client = new PythonRulesClient('http://rules-test:8000');

    await expect(client.evaluateMove(mockState, mockMove)).rejects.toThrow(
      /invalid response from python rules service/i
    );
    expect(mockRecordRulesError).toHaveBeenCalledWith('internal');
  });

  it('handles null rejections and circular error payloads without losing error metric recording', async () => {
    mockAxiosPost.mockRejectedValueOnce(null);
    const client = new PythonRulesClient('http://rules-test:8000');
    await expect(client.evaluateMove(mockState, mockMove)).rejects.toBeNull();
    expect(mockRecordRulesError).toHaveBeenCalledWith('internal');

    mockRecordRulesError.mockClear();

    const circular: Record<string, unknown> = { detail: 'boom' };
    circular.self = circular;
    const err = Object.assign(new Error('Circular payload error'), {
      response: { status: 500, data: circular },
    });
    mockAxiosPost.mockRejectedValueOnce(err);

    await expect(client.evaluateMove(mockState, mockMove)).rejects.toThrow(
      'Circular payload error'
    );
    expect(mockRecordRulesError).toHaveBeenCalledWith('internal');
  });
});

describe('ClockManager safety invariants', () => {
  beforeEach(() => {
    jest.useFakeTimers();
    jest.clearAllMocks();
  });

  afterEach(() => {
    jest.clearAllTimers();
    jest.useRealTimers();
  });

  it('prevents Infinity, NaN, and >32-bit timeRemaining from causing instant 1ms forfeits', () => {
    const onTimeout = jest.fn();
    const clock = new ClockManager({ onTimeout, disableTimers: false });

    // Unlimited / NaN clock must not arm an instant forfeit timeout
    clock.startTimer({ playerNumber: 1, timeRemaining: Number.POSITIVE_INFINITY, isAI: false });
    clock.startTimer({ playerNumber: 2, timeRemaining: Number.NaN, isAI: false });
    jest.advanceTimersByTime(10_000);
    expect(onTimeout).not.toHaveBeenCalled();
    expect(clock.hasActiveTimer(1)).toBe(false);
    expect(clock.hasActiveTimer(2)).toBe(false);

    // > 2_147_483_647 ms overflows Node's 32-bit setTimeout to 1ms if unclamped!
    clock.startTimer({ playerNumber: 3, timeRemaining: 3_000_000_000, isAI: false });
    jest.advanceTimersByTime(60_000);
    expect(onTimeout).not.toHaveBeenCalled();
    expect(clock.hasActiveTimer(3)).toBe(true);
    clock.stopAllTimers();
  });

  it('catches synchronous throws from withLock and retries without crashing the timer callback', async () => {
    const onTimeout = jest.fn();
    const withLock = jest
      .fn()
      .mockImplementationOnce(() => {
        throw new Error('sync lock failure');
      })
      .mockImplementationOnce(async (run: () => Promise<void>) => run());

    const clock = new ClockManager({ onTimeout, disableTimers: false, withLock });
    clock.startTimer({ playerNumber: 1, timeRemaining: 10, isAI: false });

    await expect(jest.advanceTimersByTimeAsync(10)).resolves.toBeUndefined();
    expect(onTimeout).not.toHaveBeenCalled();

    await jest.advanceTimersByTimeAsync(1000);
    expect(withLock).toHaveBeenCalledTimes(2);
    expect(onTimeout).toHaveBeenCalledWith(1);
    expect(clock.activeTimerCount).toBe(0);
  });
});

describe('filteredLeaderboard safety invariants', () => {
  it('guards zero gamesPlayed from producing NaN winRate and clamps invalid negative offset', async () => {
    const db = {
      $queryRaw: jest.fn().mockResolvedValue([
        {
          id: 'u1',
          username: 'Alice',
          rating: 1500,
          gamesPlayed: 0,
          gamesWon: 0,
          total: 1n as unknown as number,
        },
      ]),
    };

    const result = await filteredLeaderboard(
      db as never,
      { boardType: 'square8', limit: 10, offset: -5 },
      new Date('not-a-valid-date')
    );

    expect(result.users).toHaveLength(1);
    expect(Number.isFinite(result.users[0].winRate)).toBe(true);
    expect(result.users[0].winRate).toBe(0);
    expect(result.users[0].rank).toBe(1);
    expect(result.total).toBe(1);

    // Invalid Date must not be forwarded as a SQL parameter
    const sqlArg = db.$queryRaw.mock.calls[0][0];
    const values: unknown[] = Array.isArray(sqlArg?.values) ? sqlArg.values : [];
    expect(values.some((v) => v instanceof Date && Number.isNaN(v.getTime()))).toBe(false);
  });
});
