import {
  fetchAllReplayMoves,
  REPLAY_MOVES_MAX_PAGE_SIZE,
} from '../../../src/client/hooks/replayMovesPaging';
import type { ReplayMoveRecord } from '../../../src/client/types/replay';

function move(moveNumber: number): ReplayMoveRecord {
  return {
    moveNumber,
    turnNumber: 1,
    player: 1,
    phase: 'movement',
    moveType: 'move_stack',
    move: {},
    timestamp: null,
    thinkTimeMs: null,
  };
}

/** Fake server honouring start/limit like the real route, and refusing limit > 1000. */
function makeService(total: number) {
  const getMoves = jest.fn(async (_id: string, start = 0, _end?: number, limit = 100) => {
    if (limit < 1 || limit > 1000) throw new Error(`422 limit ${limit}`);
    const count = Math.max(0, Math.min(limit, total - start));
    return {
      moves: Array.from({ length: count }, (_, i) => move(start + i)),
      hasMore: start + limit < total,
    };
  });
  return { getMoves };
}

describe('fetchAllReplayMoves', () => {
  describe('move sequence', () => {
    it.each([
      {
        cause: 'overlap',
        pages: [
          [0, 1],
          [1, 2],
        ],
        expected: 2,
        received: 1,
      },
      {
        cause: 'skipped page boundary',
        pages: [
          [0, 1],
          [3, 4],
        ],
        expected: 2,
        received: 3,
      },
      { cause: 'out of order', pages: [[0, 2, 1]], expected: 1, received: 2 },
      { cause: 'missing middle row', pages: [[0, 1, 3]], expected: 2, received: 3 },
      { cause: 'duplicate', pages: [[0, 1, 1]], expected: 2, received: 1 },
      { cause: 'missing first row', pages: [[1, 2]], expected: 0, received: 1 },
    ])(
      'rejects $cause before returning a misaligned history',
      async ({ pages, expected, received }) => {
        const getMoves = jest.fn();
        pages.forEach((page, i) =>
          getMoves.mockResolvedValueOnce({
            moves: page.map(move),
            hasMore: i < pages.length - 1,
          })
        );
        await expect(fetchAllReplayMoves({ getMoves }, 'broken', 5)).rejects.toThrow(
          `Replay broken expected move ${expected}, received ${received}`
        );
        expect(getMoves).toHaveBeenCalledTimes(pages.length);
      }
    );

    it('accepts short contiguous pages starting at the number actually collected', async () => {
      const getMoves = jest
        .fn()
        .mockResolvedValueOnce({ moves: [move(0), move(1)], hasMore: true })
        .mockResolvedValueOnce({ moves: [move(2)], hasMore: true })
        .mockResolvedValueOnce({ moves: [move(3), move(4)], hasMore: false });
      const result = await fetchAllReplayMoves({ getMoves }, 'g', 5);
      expect(result.moves).toEqual([0, 1, 2, 3, 4].map(move));
      expect(getMoves.mock.calls.map((call) => call[1])).toEqual([0, 2, 3]);
    });
  });

  it('uses a page size of 1000, the replay server maximum', () => {
    expect(REPLAY_MOVES_MAX_PAGE_SIZE).toBe(1000);
  });

  it('fetches 2,500 moves in three pages, in order, never above limit 1000', async () => {
    const service = makeService(2500);
    const result = await fetchAllReplayMoves(service, 'g', 2500);

    expect(service.getMoves.mock.calls).toEqual([
      ['g', 0, undefined, 1000],
      ['g', 1000, undefined, 1000],
      ['g', 2000, undefined, 500],
    ]);
    expect(result.moves.map((m) => m.moveNumber)).toEqual(
      Array.from({ length: 2500 }, (_, i) => i)
    );
    expect(result.hasMore).toBe(false);
  });

  it('makes one request for exactly 1,000 moves', async () => {
    const service = makeService(1000);
    const result = await fetchAllReplayMoves(service, 'g', 1000);
    expect(service.getMoves.mock.calls).toEqual([['g', 0, undefined, 1000]]);
    expect(result.moves).toHaveLength(1000);
    expect(result.hasMore).toBe(false);
  });

  it('makes two requests for 1,001 moves', async () => {
    const service = makeService(1001);
    const result = await fetchAllReplayMoves(service, 'g', 1001);
    expect(service.getMoves.mock.calls).toEqual([
      ['g', 0, undefined, 1000],
      ['g', 1000, undefined, 1],
    ]);
    expect(result.moves).toHaveLength(1001);
  });

  it('sends exactly the remaining count for a short game', async () => {
    const service = makeService(10);
    await fetchAllReplayMoves(service, 'g', 10);
    expect(service.getMoves.mock.calls).toEqual([['g', 0, undefined, 10]]);
  });

  it('honours minLimit for the page size, still capped at 1000', async () => {
    const service = makeService(1500);
    await fetchAllReplayMoves(service, 'g', 1500, { minLimit: 1000 });
    expect(service.getMoves.mock.calls.map((c) => c[3])).toEqual([1000, 1000]);
    const short = makeService(10);
    await fetchAllReplayMoves(short, 'g', 10, { minLimit: 1000 });
    expect(short.getMoves.mock.calls).toEqual([['g', 0, undefined, 1000]]);
  });

  it('makes no request for a game with 0 moves (the server refuses limit=0)', async () => {
    const service = makeService(0);
    const result = await fetchAllReplayMoves(service, 'g', 0);
    expect(service.getMoves).not.toHaveBeenCalled();
    expect(result).toEqual({ moves: [], hasMore: false });
  });

  it('stops when the server returns fewer moves than promised', async () => {
    const service = {
      getMoves: jest.fn(async () => ({ moves: [move(0), move(1)], hasMore: false })),
    };
    const result = await fetchAllReplayMoves(service, 'g', 2500);
    expect(service.getMoves).toHaveBeenCalledTimes(1);
    expect(result.moves).toHaveLength(2);
    expect(result.hasMore).toBe(false);
  });

  it('stops on an empty page even if the server still claims hasMore', async () => {
    const service = {
      getMoves: jest
        .fn()
        .mockResolvedValueOnce({
          moves: Array.from({ length: 1000 }, (_, i) => move(i)),
          hasMore: true,
        })
        .mockResolvedValue({ moves: [], hasMore: true }),
    };
    const result = await fetchAllReplayMoves(service, 'g', 3000);
    expect(service.getMoves).toHaveBeenCalledTimes(2);
    expect(result.moves).toHaveLength(1000);
  });

  it('rejects, without looping, when the server keeps returning the same page', async () => {
    const samePage = Array.from({ length: 1000 }, (_, i) => move(i));
    const service = { getMoves: jest.fn(async () => ({ moves: samePage, hasMore: true })) };
    await expect(fetchAllReplayMoves(service, 'g', 1_000_000)).rejects.toThrow(/same page/);
    expect(service.getMoves).toHaveBeenCalledTimes(2);
  });

  it('rejects when the second page fails', async () => {
    const service = {
      getMoves: jest
        .fn()
        .mockResolvedValueOnce({
          moves: Array.from({ length: 1000 }, (_, i) => move(i)),
          hasMore: true,
        })
        .mockRejectedValueOnce(new Error('Failed to get moves: 500 Internal Server Error')),
    };
    await expect(fetchAllReplayMoves(service, 'g', 2500)).rejects.toThrow(/500/);
  });
});
