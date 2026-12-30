import { useLayoutEffect } from 'react';
import '@testing-library/jest-dom';
import userEvent from '@testing-library/user-event';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { BoardControlsOverlay } from '../../../src/client/components/BoardControlsOverlay';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import { gameApi, type UserGamesResponse } from '../../../src/client/services/api';
import * as replayHelpers from '../../../src/shared/engine/replayHelpers';

let mockUserId: string | null;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  // The account can be stable across renders even if its object is not.
  useAuth: () => ({ user: mockUserId ? { id: mockUserId } : null }),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getUserGames: jest.fn(), getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

describe('completed game browser', () => {
  const list = jest.mocked(gameApi.getUserGames);
  const props = {
    onStateChange: jest.fn(),
    onReplayModeChange: jest.fn(),
    onForkFromPosition: jest.fn(),
    defaultCollapsed: false,
  };
  const panel = () => <ReplayPanel {...props} />;
  const toggle = () => fireEvent.click(screen.getByText('Game Replay'));
  function rows(...ids: string[]): UserGamesResponse {
    return {
      games: ids.map((id) => ({
        id,
        boardType: 'hex8',
        status: 'completed',
        playerCount: 2,
        maxPlayers: 2,
        moveCount: 3,
        createdAt: '2026-01-01T00:00:00Z',
      })),
      pagination: { total: ids.length, limit: 100, offset: 0, hasMore: false },
    };
  }
  function pending() {
    let resolve!: (response: UserGamesResponse) => void;
    const promise = new Promise<UserGamesResponse>((done) => {
      resolve = done;
    });
    list.mockReturnValueOnce(promise);
    return resolve;
  }
  beforeEach(() => {
    jest.clearAllMocks();
    // A failed row assertion can leave a queued reply for the next selection.
    jest.mocked(gameApi.getGameHistory).mockReset();
    jest.mocked(gameApi.getGameDetails).mockReset();
    mockUserId = 'player';
    list.mockReset().mockResolvedValue(rows('first', 'second'));
  });

  it.each([
    ['square8', { boardType: 'square19' }, 'completed'],
    ['hex8', { boardType: 'hexagonal' }, 'completed'],
    ['square8', { maxPlayers: 3 }, 'completed'],
    ['square8', { status: 'active', moveCount: 2 }, 'completed'],
    ['hex8', { status: 'active' }, 'finished'],
    ['square8', { status: 'waiting', moveCount: 0 }, 'completed'],
    ['hex8', { status: 'paused' }, 'abandoned'],
    ['square8', { status: '' }, 'finished'],
    ['hex8', { status: 'unknown' }, 'completed'],
    ['square8', 'missing status', 'abandoned'],
  ] as const)(
    'rejects a completed %s selection with %j and accepts %s on retry',
    async (boardType, mismatch, retryStatus) => {
      const page = rows('one-ring');
      const game = page.games[0];
      game.boardType = boardType;
      game.moveCount = 1;
      list.mockResolvedValueOnce(page);
      const details = {
        ...game,
        isRated: false,
        allowSpectators: true,
        updatedAt: game.createdAt,
        players: [{ id: 'player', username: 'First', rating: 1200 }],
      };
      const reply = { ...details };
      if (mismatch === 'missing status') Reflect.deleteProperty(reply, 'status');
      else Object.assign(reply, mismatch);
      jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce(reply);
      // An opening placement at the origin is legal on both boards. Even the
      // matching game ID cannot distinguish these configurations.
      const to = boardType === 'hex8' ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
      const recording = {
        gameId: game.id,
        totalMoves: 1,
        moves: [
          {
            moveNumber: 1,
            playerId: 'player',
            playerName: 'First',
            moveType: 'place_ring',
            moveData: { type: 'place_ring', player: 1, to, placementCount: 1 },
            timestamp: game.createdAt,
          },
        ],
      };
      jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce(recording);
      const animate = jest.fn();
      render(<ReplayPanel {...props} onAnimationChange={animate} />);
      const row = await screen.findByText(game.id);
      await act(async () => {
        fireEvent.click(row);
      });
      expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
      expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
      expect(animate).not.toHaveBeenCalledWith(expect.anything());
      expect(screen.queryByText('Fork')).toBeNull();
      expect(screen.getByRole('alert')).toHaveTextContent(/does not match the selected game/i);
      jest
        .mocked(gameApi.getGameDetails)
        .mockResolvedValueOnce({ ...details, status: retryStatus });
      jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce(recording);
      await act(async () => {
        fireEvent.click(screen.getByText(game.id));
      });
      expect(screen.queryByRole('alert')).toBeNull();
      expect(props.onReplayModeChange).toHaveBeenCalledWith(true);
      fireEvent.click(screen.getByText('Fork'));
      expect(props.onForkFromPosition).toHaveBeenCalledTimes(1);
      const position = props.onForkFromPosition.mock.calls[0][0];
      expect(position.boardType).toBe(boardType);
      expect(position.players).toHaveLength(2);
      expect(position.board.stacks.size).toBe(1);
    }
  );

  describe('leaving a selected game while it loads', () => {
    async function selectPending() {
      const page = rows(...Array.from({ length: 11 }, (_, i) => 'game-' + i));
      for (const game of page.games) game.moveCount = 0;
      page.games[10].boardType = 'square8';
      list.mockResolvedValueOnce(page);
      const history = jest.mocked(gameApi.getGameHistory);
      const details = jest.mocked(gameApi.getGameDetails);
      const first = page.games[0];
      let finish!: () => void;
      let fail!: () => void;
      history.mockReturnValueOnce(
        new Promise((resolve, reject) => {
          finish = () =>
            resolve({
              gameId: first.id,
              moves: [],
              totalMoves: 0,
              result: { reason: 'abandonment' },
            });
          fail = () => reject(new Error('Read failed for game-0'));
        })
      );
      details.mockResolvedValueOnce({
        id: first.id,
        status: 'completed',
        boardType: first.boardType,
        maxPlayers: 2,
        isRated: false,
        allowSpectators: false,
        players: [
          { id: 'player', username: 'First', rating: 1200 },
          { id: 'other', username: 'Second', rating: 1200 },
        ],
        createdAt: first.createdAt,
        updatedAt: first.createdAt,
        moveCount: 0,
      });
      const view = render(panel());
      fireEvent.click(await screen.findByText(first.id));
      expect(screen.getByText(/Preparing replay/)).toBeVisible();
      props.onReplayModeChange.mockClear();
      props.onStateChange.mockClear();
      return {
        view,
        finish,
        fail,
        signal: history.mock.calls[0][1],
        sibling: details.mock.calls[0][1],
      };
    }

    it.each(['finish', 'fail'] as const)(
      'ignores a previous session’s late %s even after signing back in',
      async (outcome) => {
        const request = await selectPending();
        mockUserId = 'other';
        await act(async () => {
          request.view.rerender(panel());
        });
        expect(request.signal?.aborted).toBe(true);
        expect(request.sibling?.aborted).toBe(true);
        mockUserId = 'player';
        await act(async () => {
          request.view.rerender(panel());
        });
        expect(screen.getByText('second')).toBeVisible();
        props.onStateChange.mockClear();
        props.onReplayModeChange.mockClear();
        await act(async () => request[outcome]());
        expect(props.onStateChange).not.toHaveBeenCalled();
        expect(props.onReplayModeChange).not.toHaveBeenCalled();
        expect(screen.queryByRole('alert')).toBeNull();
        expect(screen.queryByText('Fork')).toBeNull();
        expect(screen.getByText('second')).toBeVisible();
      }
    );

    const boardFilter = (value: string) =>
      fireEvent.change(screen.getByLabelText('Filter by board type'), { target: { value } });

    it.each(['filter', 'page'])(
      'ignores a late valid response when a %s change hides the game',
      async (change) => {
        const request = await selectPending();
        if (change === 'filter') boardFilter('square8');
        else fireEvent.click(screen.getByRole('button', { name: 'Next page' }));
        expect(screen.getByText('game-10')).toBeVisible();
        expect(screen.queryByText('game-0')).toBeNull();
        await act(async () => request.finish());
        expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
        expect(props.onStateChange).not.toHaveBeenCalled();
        expect(screen.getByText('game-10')).toBeVisible();
        expect(screen.queryByText(/Preparing replay/)).toBeNull();
        expect(request.signal?.aborted).toBe(true);
        expect(request.sibling).toBe(request.signal);
        expect(list).toHaveBeenCalledTimes(1);
      }
    );

    it('aborts both reads immediately and drops a late error even after navigating back', async () => {
      const request = await selectPending();
      boardFilter('square8');
      expect(request.signal?.aborted).toBe(true);
      expect(request.sibling?.aborted).toBe(true);
      boardFilter('');
      await act(async () => request.fail());
      expect(screen.queryByRole('alert')).toBeNull();
      expect(screen.getByText('game-0')).toBeVisible();
      expect(props.onStateChange).not.toHaveBeenCalled();
    });

    it('drops a displayed load error when leaving the failed row behind', async () => {
      const request = await selectPending();
      await act(async () => request.fail());
      expect(screen.getByRole('alert')).toHaveTextContent('Read failed for game-0');
      boardFilter('square8');
      expect(screen.queryByRole('alert')).toBeNull();
      expect(screen.getByText('game-10')).toBeVisible();
    });

    it('still opens the selected replay when the filter keeps it in view', async () => {
      const request = await selectPending();
      boardFilter('hex8');
      expect(request.signal?.aborted).toBe(false);
      await act(async () => request.finish());
      expect(screen.queryByRole('alert')).toBeNull();
      expect(props.onReplayModeChange).toHaveBeenCalledWith(true);
      expect(props.onStateChange).toHaveBeenCalledWith(
        expect.objectContaining({ boardType: 'hex8' })
      );
    });
  });

  it('offers a retry instead of reporting an empty library after a silent failure', async () => {
    list.mockRejectedValueOnce(new Error());
    await act(async () => {
      render(panel());
    });
    expect(screen.queryByText(/No games found/)).toBeNull();
    expect(screen.getByText(/Failed to load your completed games/)).toBeVisible();
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    });
    expect(screen.getByText('first')).toBeVisible();
    expect(list).toHaveBeenCalledTimes(2);
  });

  it('keeps a replay with only one known account out of player filters but lets it open', async () => {
    const page = rows('partial', 'regular');
    const partial = page.games[0];
    Object.assign(partial, { playerCount: 1, numPlayers: 1, moveCount: 0 });
    list.mockResolvedValueOnce(page);
    jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
      ...partial,
      isRated: false,
      allowSpectators: false,
      updatedAt: partial.createdAt,
      players: [{ id: 'player', username: 'First', rating: 1200 }],
    });
    jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
      gameId: partial.id,
      moves: [],
      totalMoves: 0,
      result: { reason: 'abandonment' },
    });
    render(panel());
    const row = await screen.findByRole('button', { name: /^partial / });
    expect(row).not.toHaveTextContent('1P');
    expect(row).toHaveAccessibleName(/player count unavailable/i);
    const filter = screen.getByLabelText('Filter by player count');
    fireEvent.change(filter, { target: { value: '2' } });
    expect(screen.queryByText('partial')).toBeNull();
    expect(screen.getByText('regular')).toBeVisible();
    fireEvent.change(filter, { target: { value: '' } });
    await act(async () => {
      fireEvent.click(screen.getByText('partial'));
    });
    expect(props.onReplayModeChange).toHaveBeenCalledWith(true);
    expect(props.onStateChange).toHaveBeenLastCalledWith(
      expect.objectContaining({
        boardType: 'hex8',
        players: [expect.any(Object), expect.any(Object)],
      })
    );
    expect(list).toHaveBeenCalledTimes(1);
  });

  it('does not show a real replay date for the server missing-date placeholder', async () => {
    const page = rows('undated');
    page.games[0].createdAt = new Date(0).toISOString();
    page.games[0].outcome = 'timeout';
    list.mockResolvedValueOnce(page);
    render(panel());
    const row = await screen.findByRole('button', { name: /^undated / });
    expect(row).toHaveTextContent('Timeout');
    expect(row).toHaveTextContent('—');
  });

  describe('older game access', () => {
    const older = () => screen.getByRole('button', { name: 'Load older games' });
    const loadMore = async () => {
      await act(async () => {
        fireEvent.click(older());
      });
    };
    function batch(offset: number, total = 150) {
      const count = Math.min(100, total - offset);
      const result = rows(...Array.from({ length: count }, (_, i) => 'g' + (offset + i)));
      result.pagination = { offset, total, limit: 100, hasMore: offset + count < total };
      return result;
    }

    describe('verified replay pages', () => {
      it.each([
        ['negative moves', { moveCount: -1 }],
        ['missing moves', { moveCount: undefined }],
        ['non-numeric moves', { moveCount: '0' }],
        ['winner outside seats', { winnerSeat: 3 }],
        ['wrong player alias', { numPlayers: 3 }],
        ['missing seats', { playerCount: undefined }],
        ['invalid board', { boardType: 'unknown' }],
        ['unfinished', { status: 'active' }],
        ['duplicate', { id: 'good' }],
        ['path segment', { id: '../game' }],
        ['non-text date', { createdAt: null }],
        ['non-text source', { source: {} }],
        ['non-boolean source availability', { source: 'online_game', sourceAvailable: 'false' }],
        ['non-text reason', { resultReason: { reason: 'timeout' } }],
      ] as const)(
        'rejects %s before any row can be selected and permits retry',
        async (_, patch) => {
          const bad = rows('good', 'invalid');
          Object.assign(bad.games[1], patch);
          list.mockResolvedValueOnce(bad);
          await act(async () => {
            render(panel());
          });
          expect(screen.queryByText('good')).toBeNull();
          expect(screen.getByText(/game list changed/i)).toBeVisible();
          await act(async () => {
            fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
          });
          expect(screen.getByText('first')).toBeVisible();
          expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 0]);
        }
      );

      it.each([
        ['row', { moveCount: 1.5 }, {}],
        ['total', {}, { total: 149 }],
        ['hasMore', {}, { hasMore: true }],
        ['limit', {}, { limit: 50 }],
      ] as const)(
        'keeps previous results and the request offset on an invalid older %s',
        async (_, row, pagination) => {
          const bad = batch(100);
          Object.assign(bad.games[21], row);
          Object.assign(bad.pagination, pagination);
          list
            .mockResolvedValueOnce(batch(0))
            .mockResolvedValueOnce(bad)
            .mockResolvedValueOnce(batch(100));
          await act(async () => {
            render(panel());
          });
          await loadMore();
          expect(screen.getByRole('alert')).toHaveTextContent(/older games/i);
          expect(screen.getByText('g0')).toBeVisible();
          expect(screen.getByText('1–10 of 100')).toBeVisible();
          await loadMore();
          expect(screen.getByText('1–10 of 150')).toBeVisible();
          expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 100, 100]);
        }
      );
    });

    describe('recording list deadline', () => {
      beforeEach(() => {
        jest.useFakeTimers({ doNotFake: ['queueMicrotask', 'nextTick'] });
      });
      afterEach(() => {
        jest.useRealTimers();
      });

      it.each(['Retry', 'reopen'])(
        'can recover the first page on %s after a timeout',
        async (action) => {
          const stale = pending();
          render(panel());
          await act(async () => {
            jest.advanceTimersByTime(14_999);
          });
          expect(screen.getByText(/Loading games/)).toBeVisible();
          await act(async () => {
            jest.advanceTimersByTime(1);
          });
          expect(screen.queryByText(/Loading games/)).toBeNull();
          expect(screen.getByText(/timed out/i)).toBeVisible();
          expect(list.mock.calls[0][1]?.signal?.aborted).toBe(true);
          expect(list).toHaveBeenCalledTimes(1);
          if (action === 'reopen') toggle();
          await act(async () => {
            if (action === 'reopen') toggle();
            else fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
          });
          expect(screen.getByText('first')).toBeVisible();
          await act(async () => stale(rows('obsolete')));
          expect(screen.queryByText(/obsolete|timed out/i)).toBeNull();
          expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 0]);
          expect(jest.getTimerCount()).toBe(0);
        }
      );

      it('keeps the confirmed list and retries only the timed out batch', async () => {
        list.mockResolvedValueOnce(batch(0));
        const stale = pending();
        list.mockResolvedValueOnce(batch(100));
        await act(async () => {
          render(panel());
        });
        await loadMore();
        await act(async () => {
          jest.advanceTimersByTime(15_000);
        });
        expect(older()).toBeEnabled();
        expect(screen.getByText(/could not load older games/i)).toBeVisible();
        expect(screen.getByText('g0')).toBeVisible();
        expect(list.mock.calls[1][1]?.signal?.aborted).toBe(true);
        await act(async () => stale(batch(100, 500)));
        expect(screen.getByText(/100 of 150/)).toBeVisible();
        await loadMore();
        expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 100, 100]);
        expect(list.mock.calls.map(([, , viewer]) => viewer)).toEqual([
          'player',
          'player',
          'player',
        ]);
        expect(screen.getByText('1–10 of 150')).toBeVisible();
        expect(screen.queryByText(/could not load older games/i)).toBeNull();
        expect(jest.getTimerCount()).toBe(0);
      });

      it.each(['collapse', 'unmount', 'sign out'])(
        'releases the live read on %s',
        async (reason) => {
          const stale = pending();
          const page = render(panel());
          const signal = list.mock.calls[0][1]?.signal;
          if (reason === 'unmount') page.unmount();
          else if (reason === 'collapse') toggle();
          else {
            mockUserId = null;
            page.rerender(panel());
          }
          expect(signal?.aborted).toBe(true);
          expect(jest.getTimerCount()).toBe(0);
          await act(async () => stale(rows('obsolete')));
          expect(screen.queryByText('obsolete')).toBeNull();
          expect(list).toHaveBeenCalledTimes(1);
        }
      );
    });

    it('loads 101–150 only on request and keeps active filters even with no matches yet', async () => {
      const remaining = batch(100);
      remaining.games[49].boardType = 'square19';
      list.mockResolvedValueOnce(batch(0)).mockResolvedValueOnce(remaining);
      await act(async () => {
        render(panel());
      });
      expect(screen.getByText(/100 of 150/)).toBeVisible();
      fireEvent.change(screen.getByLabelText('Filter by board type'), {
        target: { value: 'square19' },
      });
      expect(screen.queryByText('g0')).toBeNull();
      expect(list).toHaveBeenCalledTimes(1);
      await loadMore();
      expect(list).toHaveBeenNthCalledWith(
        2,
        'player',
        {
          limit: 100,
          offset: 100,
          status: 'completed',
          signal: expect.any(AbortSignal),
        },
        'player'
      );
      expect(screen.getByText('g149')).toBeVisible();
      expect(screen.queryByText('g0')).toBeNull();
      expect(screen.queryByRole('button', { name: 'Load older games' })).toBeNull();
      fireEvent.change(screen.getByLabelText('Filter by board type'), { target: { value: '' } });
      expect(screen.getByText('1–10 of 150')).toBeVisible();
      expect(list).toHaveBeenCalledTimes(2);
    });

    it('keeps matching ID prefixes distinct across pages and opens the chosen recording', async () => {
      const page = rows(
        'imported-001',
        ...Array.from({ length: 9 }, (_, i) => 'g' + i),
        'imported-002'
      );
      page.games[0].moveCount = 0;
      page.games[10].moveCount = 0;
      list.mockResolvedValueOnce(page);
      const selected = page.games[10];
      jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
        ...selected,
        isRated: false,
        allowSpectators: false,
        updatedAt: selected.createdAt,
        players: [{ id: 'player', username: 'First', rating: 1200 }],
      });
      jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
        gameId: selected.id,
        moves: [],
        totalMoves: 0,
        result: { reason: 'abandonment' },
      });
      await act(async () => {
        render(panel());
      });
      expect(screen.getByRole('button', { name: /imported-001/ })).toBeVisible();
      expect(screen.queryByText('imported-002')).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Next page' }));
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: /imported-002/ }));
      });
      expect(gameApi.getGameHistory).toHaveBeenCalledWith(
        'imported-002',
        expect.any(AbortSignal),
        'player'
      );
      expect(gameApi.getGameDetails).toHaveBeenCalledWith(
        'imported-002',
        expect.any(AbortSignal),
        'player'
      );
      expect(props.onReplayModeChange).toHaveBeenCalledWith(true);
      expect(list).toHaveBeenCalledTimes(1);
    });

    it('keeps a winner, a tie and a missing result distinct across a page boundary', async () => {
      const page = rows(
        ...Array.from({ length: 9 }, (_, i) => 'g' + i),
        'practice-win',
        'practice-tie',
        'practice-unknown'
      );
      Object.assign(page.games[9], {
        outcome: 'draw',
        resultReason: 'game_completed',
        winnerSeat: 2,
      });
      Object.assign(page.games[10], {
        resultReason: 'game_completed',
        createdAt: new Date(0).toISOString(),
        playerCount: 1,
      });
      Object.assign(page.games[11], { outcome: 'draw', outcomeAvailable: false });
      list.mockResolvedValueOnce(page);
      render(panel());
      expect(await screen.findByRole('button', { name: /practice-win.*P2 won/ })).toBeVisible();
      fireEvent.click(screen.getByRole('button', { name: 'Next page' }));
      expect(screen.getByText('practice-unknown')).toBeVisible();
      fireEvent.change(screen.getByLabelText('Filter by outcome'), { target: { value: 'draw' } });
      const tied = screen.getByRole('button', {
        name: /practice-tie.*player count unavailable.*Stalemate/i,
      });
      expect(tied).toHaveTextContent('—');
      expect(screen.queryByText('practice-win')).toBeNull();
      expect(screen.queryByText('practice-unknown')).toBeNull();
      expect(list).toHaveBeenCalledTimes(1);
    });

    it('keeps a filtered recording identifiable without carrying collisions across accounts', async () => {
      const page = rows('practice-A', 'practice-B');
      page.games[1].boardType = 'square8';
      list.mockResolvedValueOnce(page).mockResolvedValueOnce(rows('practice-C'));
      const view = render(panel());
      await screen.findByText('1–2 of 2');
      fireEvent.change(screen.getByLabelText('Filter by board type'), {
        target: { value: 'square8' },
      });
      expect(screen.getByText('practice-B')).toBeVisible();
      expect(screen.queryByText('practice-A')).toBeNull();
      mockUserId = 'next';
      await act(async () => {
        view.rerender(panel());
      });
      expect(screen.getByText('practice')).toBeVisible();
      expect(screen.queryByText('practice-B')).toBeNull();
    });

    it('expands the short ID when a later batch reveals a collision', async () => {
      const first = batch(0, 101);
      const last = batch(100, 101);
      first.games[0].id = 'training-10';
      last.games[0].id = 'training-11';
      list.mockResolvedValueOnce(first).mockResolvedValueOnce(last);
      render(panel());
      await screen.findByText('training');
      await loadMore();
      expect(screen.getByText('training-10')).toBeVisible();
      expect(screen.queryByText('training-11')).toBeNull();
      expect(list).toHaveBeenCalledTimes(2);
    });

    it.each([
      ['board', { boardType: 'square8' }, true],
      ['length', { moveCount: 6 }, true],
      ['source withdrawn', { sourceAvailable: false }, true],
      ['source whitespace only', { source: ' online_game ' }, false],
      ['filtered out', { playerCount: 1 }, true],
      ['winner name only', { winnerName: 'Renamed' }, false],
      ['winner', { winnerSeat: 2 }, true],
      ['ending', { resultReason: 'timeout' }, true],
      ['unchanged', {}, false],
    ] as const)(
      'rechecks a selected row on a later overlapping page (%s)',
      async (_, change, changed) => {
        const first = batch(0, 101);
        const game = first.games[0];
        game.moveCount = 0;
        game.source = 'online_game';
        game.sourceAvailable = true;
        const next = batch(100, 101);
        next.games[0] = { ...game, ...change };
        list.mockResolvedValueOnce(first);
        const finish = pending();
        const history = jest.mocked(gameApi.getGameHistory);
        const details = jest.mocked(gameApi.getGameDetails);
        let release!: () => void;
        const wait = new Promise<void>((resolve) => {
          release = resolve;
        });
        const recording = {
          gameId: game.id,
          moves: [],
          totalMoves: 0,
          result: { reason: 'abandonment' as const },
        };
        const original = {
          ...game,
          isRated: false,
          allowSpectators: false,
          updatedAt: game.createdAt,
          players: [{ id: 'player', username: 'First', rating: 1200 }],
        };
        history.mockReturnValueOnce(wait.then(() => recording));
        details.mockReturnValueOnce(wait.then(() => original));
        render(panel());
        await screen.findByText(game.id);
        await loadMore();
        if ('playerCount' in change) {
          fireEvent.change(screen.getByLabelText('Filter by player count'), {
            target: { value: '2' },
          });
        }
        fireEvent.click(screen.getByText(game.id));
        expect(screen.getByText(/Preparing replay/)).toBeVisible();
        screen.getByRole('button', { name: 'Cancel loading replay' }).focus();
        await act(async () => finish(next));
        expect(history.mock.calls[0][1]?.aborted).toBe(changed);
        expect(details.mock.calls[0][1]?.aborted).toBe(changed);
        await act(async () => release());
        expect(screen.queryByText(/Preparing replay/)).toBeNull();
        if (changed) {
          expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
          expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
          expect(screen.getByRole('alert')).toHaveTextContent(/recording changed/i);
          if ('playerCount' in change) {
            expect(screen.queryByText(game.id)).toBeNull();
            expect(screen.getByRole('button', { name: /Game Replay/ })).toHaveFocus();
          } else {
            expect(screen.getByText(game.id).closest('button')).toHaveFocus();
          }
          if ('moveCount' in change) expect(screen.getByText('6 moves')).toBeVisible();
          if ('boardType' in change) {
            history.mockResolvedValueOnce(recording);
            details.mockResolvedValueOnce({ ...original, ...change });
            await act(async () => {
              fireEvent.click(screen.getByText(game.id));
            });
            expect(screen.queryByRole('alert')).toBeNull();
            expect(props.onStateChange).toHaveBeenCalledWith(expect.objectContaining(change));
          }
        } else {
          expect(props.onReplayModeChange).toHaveBeenCalledWith(true);
        }
        expect(list).toHaveBeenCalledTimes(2);
      }
    );

    describe('an older page arriving during playback', () => {
      async function playWhileLoading() {
        const first = batch(0, 101);
        const game = first.games[0];
        Object.assign(game, { boardType: 'square8', moveCount: 1 });
        list.mockResolvedValueOnce(first);
        const finish = pending();
        jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
          gameId: game.id,
          totalMoves: 1,
          moves: [
            {
              moveNumber: 1,
              playerId: 'player',
              playerName: 'First',
              moveType: 'place_ring',
              moveData: { type: 'place_ring', player: 1, to: { x: 0, y: 0 }, placementCount: 1 },
              timestamp: game.createdAt,
            },
          ],
        });
        jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
          ...game,
          isRated: false,
          allowSpectators: false,
          updatedAt: game.createdAt,
          players: [{ id: 'player', username: 'First', rating: 1200 }],
        });
        const animate = jest.fn();
        render(<ReplayPanel {...props} onAnimationChange={animate} />);
        await screen.findByText(game.id);
        fireEvent.change(screen.getByLabelText('Filter by board type'), {
          target: { value: 'square8' },
        });
        await loadMore();
        await act(async () => {
          fireEvent.click(screen.getByText(game.id));
        });
        fireEvent.click(screen.getByLabelText('Play'));
        const pause = screen.getByLabelText('Pause');
        pause.focus();
        expect(screen.getByText('Fork')).toBeVisible();
        const next = batch(100, 101);
        next.games[0] = { ...game };
        return { animate, pause, next, finish };
      }

      beforeEach(() => {
        jest.useFakeTimers({ doNotFake: ['queueMicrotask', 'nextTick'] });
      });
      afterEach(() => {
        jest.useRealTimers();
      });

      it('withdraws the old board, fork and timer and focuses the corrected row', async () => {
        const { animate, next, finish } = await playWhileLoading();
        next.games[0].moveCount = 3;
        await act(async () => finish(next));
        expect(screen.queryByText('Fork')).toBeNull();
        expect(screen.getByRole('alert')).toHaveTextContent(/recording changed/i);
        const corrected = screen.getByRole('button', { name: /^g0 / });
        expect(corrected).toHaveFocus();
        expect(props.onReplayModeChange).toHaveBeenLastCalledWith(false);
        expect(props.onStateChange).toHaveBeenLastCalledWith(null);
        expect(animate).toHaveBeenLastCalledWith(null);
        const calls = props.onStateChange.mock.calls.length;
        expect(fireEvent.keyDown(corrected, { key: 'ArrowRight' })).toBe(true);
        act(() => {
          jest.advanceTimersByTime(2000);
        });
        expect(props.onStateChange).toHaveBeenCalledTimes(calls);
        expect(gameApi.getGameHistory).toHaveBeenCalledTimes(1);
      });

      it('returns focus from help to the panel if a corrected row no longer matches the filter', async () => {
        const { next, finish } = await playWhileLoading();
        const help = render(<BoardControlsOverlay mode="sandbox" onClose={jest.fn()} />);
        next.games[0].boardType = 'hex8';
        await act(async () => finish(next));
        expect(screen.getByLabelText('Close board controls')).toHaveFocus();
        help.unmount();
        expect(screen.getByRole('button', { name: /Game Replay/ })).toHaveFocus();
        expect(screen.queryByText('g0')).toBeNull();
        expect(screen.getByLabelText('Filter by board type')).toHaveValue('square8');
      });

      it('keeps playing when only the displayed winner name changes', async () => {
        const { pause, next, finish } = await playWhileLoading();
        next.games[0].winnerName = 'Updated';
        await act(async () => finish(next));
        expect(pause).toHaveFocus();
        expect(screen.queryByRole('alert')).toBeNull();
        act(() => {
          jest.advanceTimersByTime(1000);
        });
        expect(screen.getByLabelText('Playback position')).toHaveValue('1');
      });
    });

    it('keeps a filtered list usable when an overlapping correction removes the final page', async () => {
      const first = batch(0, 101);
      for (const game of first.games.slice(0, 11)) game.boardType = 'square8';
      const next = batch(100, 101);
      next.games[0].id = 'g10';
      list.mockResolvedValueOnce(first).mockResolvedValueOnce(next);
      render(panel());
      await screen.findByText('g0');
      fireEvent.change(screen.getByLabelText('Filter by board type'), {
        target: { value: 'square8' },
      });
      fireEvent.click(screen.getByLabelText('Next page'));
      expect(screen.getByText('g10')).toBeVisible();
      await loadMore();
      expect(screen.getByLabelText('Filter by board type')).toHaveValue('square8');
      expect(screen.getByText('g0')).toBeVisible();
      expect(screen.queryByText('g10')).toBeNull();
      expect(screen.getByText('1–10 of 10')).toBeVisible();
    });

    it.each([false, true])(
      'restores focus when a pending row shifts off this page (Help open %s)',
      async (withHelp) => {
        const first = batch(0, 101);
        for (const game of first.games.slice(0, 12)) game.boardType = 'square8';
        const next = batch(100, 101);
        next.games[0].id = 'g0';
        list.mockResolvedValueOnce(first);
        const finish = pending();
        const history = jest.mocked(gameApi.getGameHistory);
        history.mockReturnValueOnce(new Promise(() => {}));
        jest.mocked(gameApi.getGameDetails).mockReturnValueOnce(new Promise(() => {}));
        render(panel());
        await screen.findByText('g0');
        fireEvent.change(screen.getByLabelText('Filter by board type'), {
          target: { value: 'square8' },
        });
        fireEvent.click(screen.getByLabelText('Next page'));
        await loadMore();
        const row = screen.getByRole('button', { name: /^g10 / });
        row.focus();
        fireEvent.click(row);
        const help = withHelp
          ? render(<BoardControlsOverlay mode="sandbox" onClose={jest.fn()} />)
          : null;
        await act(async () => finish(next));
        if (help) {
          expect(screen.getByLabelText('Close board controls')).toHaveFocus();
          help.unmount();
        }
        expect(screen.getByRole('button', { name: /Game Replay/ })).toHaveFocus();
        expect(screen.queryByText('g10')).toBeNull();
        expect(screen.getByText('g11')).toBeVisible();
        expect(history.mock.calls[0][1]?.aborted).toBe(false);
        const cancel = screen.getByRole('button', { name: 'Cancel loading replay' });
        cancel.focus();
        await act(async () => {
          fireEvent.click(cancel);
        });
        expect(history.mock.calls[0][1]?.aborted).toBe(true);
        expect(screen.getByRole('button', { name: /Game Replay/ })).toHaveFocus();
      }
    );

    it('deduplicates overlapping pages but advances by the raw page size', async () => {
      const overlap = batch(100, 201);
      overlap.games[0].id = 'g99';
      list
        .mockResolvedValueOnce(batch(0, 201))
        .mockResolvedValueOnce(overlap)
        .mockResolvedValueOnce(batch(200, 201));
      await act(async () => {
        render(panel());
      });
      await loadMore();
      expect(screen.getByText('1–10 of 199')).toBeVisible();
      expect(list).toHaveBeenCalledTimes(2);
      await loadMore();
      expect(list).toHaveBeenLastCalledWith(
        'player',
        expect.objectContaining({ offset: 200 }),
        'player'
      );
      expect(screen.getByText('1–10 of 200')).toBeVisible();
    });

    it('reports the page that actually failed if a stale selection changes the next action', async () => {
      const page = batch(0, 101);
      const game = page.games[0];
      list.mockResolvedValueOnce(page).mockRejectedValueOnce(new Error('Offline'));
      jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
        ...game,
        moveCount: 0,
        isRated: false,
        allowSpectators: false,
        updatedAt: game.createdAt,
        players: [{ id: 'player', username: 'First', rating: 1200 }],
      });
      jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
        gameId: game.id,
        moves: [],
        totalMoves: 0,
      });
      render(panel());
      const row = await screen.findByText(game.id);
      await loadMore();
      await act(async () => {
        fireEvent.click(row);
      });
      expect(screen.getByRole('button', { name: 'Refresh games' })).toBeEnabled();
      expect(screen.queryByText(/Could not refresh games/)).toBeNull();
      expect(screen.getByText(/Could not load older games/)).toBeVisible();
    });

    describe('a changing list across valid pages', () => {
      const refresh = () => screen.getByRole('button', { name: 'Refresh games' });
      const reload = async () => {
        await act(async () => {
          fireEvent.click(refresh());
        });
      };

      async function shiftedList() {
        // A newer completion pushed g99 across the boundary after the first read.
        const last = batch(100, 102);
        last.games[0].id = 'g99';
        last.games[1].id = 'g100';
        list.mockResolvedValueOnce(batch(0, 101)).mockResolvedValueOnce(last);
        const page = render(panel());
        await screen.findByText('g0');
        await loadMore();
        expect(screen.getByText('1–10 of 101')).toBeVisible();
        expect(screen.queryByRole('button', { name: 'Load older games' })).toBeNull();
        expect(list).toHaveBeenCalledTimes(2);
        return page;
      }

      describe('list action focus', () => {
        it('moves from Retry to the results, then tabs into the first game', async () => {
          const user = userEvent.setup();
          list.mockRejectedValueOnce(new Error('Offline'));
          render(panel());
          const retry = await screen.findByRole('button', { name: 'Retry' });
          retry.focus();
          await user.keyboard('{Enter}');
          expect(await screen.findByText('first')).toBeVisible();
          expect(document.activeElement).toHaveAccessibleName('Replay results');
          await user.tab();
          expect(screen.getByRole('button', { name: /^first / })).toHaveFocus();
        });

        it('keeps a return target behind Help when Refresh empties the list', async () => {
          const user = userEvent.setup();
          await shiftedList();
          const finish = pending();
          refresh().focus();
          await user.keyboard('{Enter}');
          const help = render(<BoardControlsOverlay mode="sandbox" onClose={jest.fn()} />);
          await act(async () => finish(rows()));
          expect(screen.getByLabelText('Close board controls')).toHaveFocus();
          help.unmount();
          expect(screen.getByText(/No games found/)).toBeVisible();
          expect(document.activeElement).toHaveAccessibleName('Replay results');
          await user.tab({ shift: true });
          expect(screen.getByLabelText('Filter by source')).toHaveFocus();
        });

        it('returns to the action after a failed refresh and leaves a later focus choice alone', async () => {
          const user = userEvent.setup();
          await shiftedList();
          list.mockRejectedValueOnce(new Error('Offline'));
          refresh().focus();
          await user.keyboard('{Enter}');
          expect(await screen.findByRole('alert')).toHaveTextContent(/could not refresh/i);
          expect(refresh()).toHaveFocus();
          const finish = pending();
          await user.keyboard('{Enter}');
          const results = screen.getByRole('region', { name: 'Replay results' });
          expect(results).toHaveFocus();
          expect(results).toHaveAttribute('aria-busy', 'true');
          const filter = screen.getByLabelText('Filter by board type');
          filter.focus();
          await act(async () => finish(rows('latest')));
          expect(filter).toHaveFocus();
          expect(results).toHaveAttribute('aria-busy', 'false');
          expect(screen.getByText('latest')).toBeVisible();
        });

        it('can load successive pages from the keyboard through the last result', async () => {
          const user = userEvent.setup();
          list
            .mockResolvedValueOnce(batch(0, 201))
            .mockResolvedValueOnce(batch(100, 201))
            .mockResolvedValueOnce(batch(200, 201));
          render(panel());
          await screen.findByText('g0');
          older().focus();
          await user.keyboard('{Enter}');
          expect(older()).toHaveFocus();
          await user.keyboard('{Enter}');
          expect(screen.getByText('1–10 of 201')).toBeVisible();
          expect(document.activeElement).toHaveAccessibleName('Replay results');
          expect(list).toHaveBeenCalledTimes(3);
        });
      });

      it('allows an explicit refresh with an empty filter result and keeps that filter', async () => {
        await shiftedList();
        const board = screen.getByLabelText('Filter by board type');
        fireEvent.change(board, { target: { value: 'square8' } });
        expect(screen.queryByText('g0')).toBeNull();
        expect(screen.getByText(/The game list changed/)).toBeVisible();
        expect(list).toHaveBeenCalledTimes(2);

        const latest = batch(0, 102);
        latest.games.forEach((game, i) => {
          game.id = i === 0 ? 'new' : 'g' + (i - 1);
        });
        latest.games[0].boardType = 'square8';
        list.mockResolvedValueOnce(latest);
        await reload();
        expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 100, 0]);
        expect(screen.getByLabelText('Filter by board type')).toHaveValue('square8');
        expect(screen.getByText('new')).toBeVisible();
        expect(screen.queryByText('g0')).toBeNull();
        expect(screen.getByText(/100 of 102/)).toBeVisible();
        expect(older()).toBeEnabled();
      });

      it('retains page two on an invalid refresh and resets only on success', async () => {
        await shiftedList();
        fireEvent.click(screen.getByLabelText('Next page'));
        list.mockResolvedValueOnce(batch(100)).mockResolvedValueOnce(rows('latest'));
        await reload();
        expect(screen.getByRole('alert')).toHaveTextContent(/could not refresh/i);
        expect(screen.getByText('g10')).toBeVisible();
        await reload();
        expect(screen.getByText('latest')).toBeVisible();
        expect(screen.queryByText('g0')).toBeNull();
        expect(screen.queryByRole('alert')).toBeNull();
        expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
        expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 100, 0, 0]);
      });

      it.each(['collapse', 'viewer'])('discards a stale refresh on %s', async (reason) => {
        const page = await shiftedList();
        const finish = pending();
        fireEvent.click(refresh());
        expect(refresh()).toBeDisabled();
        expect(screen.queryByText('g0')).toBeNull();
        const signal = list.mock.calls[2][1]?.signal;
        if (reason === 'collapse') {
          toggle();
          toggle();
        } else {
          mockUserId = 'next';
          page.rerender(panel());
        }
        expect(signal?.aborted).toBe(true);
        await act(async () => finish(rows('stale')));
        expect(screen.queryByText('stale')).toBeNull();
        if (reason === 'collapse') {
          expect(list).toHaveBeenCalledTimes(3);
          expect(screen.getByText('g0')).toBeVisible();
          expect(screen.getByRole('region', { name: 'Replay results' })).toHaveAttribute(
            'aria-busy',
            'false'
          );
          expect(refresh()).toBeEnabled();
        } else {
          expect(screen.getByText('first')).toBeVisible();
          expect(screen.queryByText('g0')).toBeNull();
          expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
        }
      });

      it('keeps the last page on a silent failure but clears it on a confirmed empty refresh', async () => {
        await shiftedList();
        list.mockRejectedValueOnce(new Error(' ')).mockResolvedValueOnce(rows());
        await reload();
        expect(screen.getByRole('alert')).toHaveTextContent('Could not refresh games');
        expect(screen.getByText('g0')).toBeVisible();
        await reload();
        expect(screen.queryByText('g0')).toBeNull();
        expect(screen.queryByRole('alert')).toBeNull();
        expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
        expect(screen.getByText(/No games found/)).toBeVisible();
        expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 100, 0, 0]);
      });

      it('retires pending replay reads when the user refreshes', async () => {
        await shiftedList();
        const history = jest.mocked(gameApi.getGameHistory);
        const details = jest.mocked(gameApi.getGameDetails);
        let fail!: () => void;
        const delayed = new Promise<never>((_, reject) => {
          fail = () => reject(new Error('Old selection'));
        });
        history.mockReturnValueOnce(delayed);
        details.mockReturnValueOnce(delayed);
        fireEvent.click(screen.getByText('g0'));
        expect(screen.getByText(/Preparing replay/)).toBeVisible();
        await reload();
        expect(history.mock.calls[0][1]?.aborted).toBe(true);
        expect(details.mock.calls[0][1]?.aborted).toBe(true);
        await act(async () => fail());
        expect(screen.queryByRole('alert')).toBeNull();
        expect(screen.queryByText(/Preparing replay/)).toBeNull();
        expect(screen.getByText('first')).toBeVisible();
      });

      it('also offers recovery when the latest total drops below the cached count', async () => {
        const last = rows();
        last.pagination = { offset: 100, total: 99, limit: 100, hasMore: false };
        list.mockResolvedValueOnce(batch(0, 101)).mockResolvedValueOnce(last);
        render(panel());
        await screen.findByText('g0');
        await loadMore();
        expect(refresh()).toBeEnabled();
        expect(screen.queryByText(/100 of 99/)).toBeNull();
      });

      it('can recover the game skipped after a removal even when the final count looks right', async () => {
        // The first game disappeared. g100 moved to the last spot on page one
        // while g101 is the only row now returned at offset 100.
        const last = batch(100, 101);
        last.games[0].id = 'g101';
        const latest = batch(0, 101);
        latest.games.forEach((game, i) => {
          game.id = 'g' + (i + 1);
        });
        latest.games[99].boardType = 'square8';
        list
          .mockResolvedValueOnce(batch(0, 102))
          .mockResolvedValueOnce(last)
          .mockResolvedValueOnce(latest)
          .mockResolvedValueOnce(last);
        render(panel());
        await screen.findByText('g0');
        await loadMore();
        expect(screen.getByText('1–10 of 101')).toBeVisible();
        fireEvent.change(screen.getByLabelText('Filter by board type'), {
          target: { value: 'square8' },
        });
        expect(screen.queryByText('g100')).toBeNull();
        expect(refresh()).toBeEnabled();
        await reload();
        expect(screen.getByText('g100')).toBeVisible();
        await loadMore();
        expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
        expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 100, 0, 100]);
      });

      it('remembers a removal on a middle page until the last page arrives', async () => {
        const middle = batch(100, 201);
        middle.games.forEach((game, i) => {
          game.id = 'g' + (i + 101);
        });
        const last = batch(200, 201);
        last.games[0].id = 'g201';
        list
          .mockResolvedValueOnce(batch(0, 202))
          .mockResolvedValueOnce(middle)
          .mockResolvedValueOnce(last);
        render(panel());
        await screen.findByText('g0');
        await loadMore();
        expect(older()).toBeEnabled();
        await loadMore();
        expect(screen.getByText('1–10 of 201')).toBeVisible();
        expect(refresh()).toBeEnabled();
        expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 100, 200]);
      });

      it('leaves an unchanged complete list alone', async () => {
        list.mockResolvedValueOnce(batch(0, 101)).mockResolvedValueOnce(batch(100, 101));
        render(panel());
        await screen.findByText('g0');
        await loadMore();
        expect(screen.getByText('1–10 of 101')).toBeVisible();
        expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
        expect(list).toHaveBeenCalledTimes(2);
      });
    });

    it('keeps the list usable after a failed page and retries the same offset once', async () => {
      list
        .mockResolvedValueOnce(batch(0))
        .mockRejectedValueOnce(new Error('Offline'))
        .mockResolvedValueOnce(batch(100));
      await act(async () => {
        render(panel());
      });
      await loadMore();
      expect(screen.getByRole('alert')).toHaveTextContent(/older games/i);
      fireEvent.click(screen.getByLabelText('Next page'));
      expect(screen.getByText('g10')).toBeVisible();
      await loadMore();
      expect(screen.queryByRole('alert')).toBeNull();
      expect(screen.getByText('11–20 of 150')).toBeVisible();
      expect(list.mock.calls.map(([, options]) => options?.offset)).toEqual([0, 100, 100]);
    });

    it.each(['wrong offset', 'empty page', 'unusable rows'])(
      'retains the previous page on %s',
      async (defect) => {
        const bad = batch(100, 201);
        if (defect === 'wrong offset') bad.pagination.offset = 0;
        if (defect === 'empty page') bad.games = [];
        if (defect === 'unusable rows') bad.games = [null] as unknown as UserGamesResponse['games'];
        list.mockResolvedValueOnce(batch(0, 201)).mockResolvedValueOnce(bad);
        await act(async () => {
          render(panel());
        });
        await loadMore();
        expect(screen.getByRole('alert')).toHaveTextContent(/older games/i);
        expect(screen.getByText('g0')).toBeVisible();
        expect(older()).toBeEnabled();
        expect(list).toHaveBeenCalledTimes(2);
      }
    );

    it.each(['collapse', 'viewer'])(
      'ignores a cancelled older response after %s',
      async (reason) => {
        list.mockResolvedValueOnce(batch(0));
        const finish = pending();
        const page = render(panel());
        await act(async () => {
          page.rerender(panel());
        });
        fireEvent.click(older());
        expect(older()).toBeDisabled();
        fireEvent.click(older());
        expect(list).toHaveBeenCalledTimes(2);
        if (reason === 'viewer') {
          mockUserId = 'next';
          page.rerender(panel());
        } else {
          toggle();
          toggle();
        }
        await act(async () => {
          finish(batch(100));
        });
        if (reason === 'viewer') {
          expect(list).toHaveBeenLastCalledWith(
            'next',
            expect.objectContaining({ offset: 0 }),
            'next'
          );
          expect(screen.getByText('first')).toBeVisible();
          expect(screen.queryByText('g0')).toBeNull();
          expect(screen.getByText('1–2 of 2')).toBeVisible();
        } else {
          expect(list).toHaveBeenCalledTimes(2);
          expect(older()).toBeEnabled();
          expect(screen.getByText('1–10 of 100')).toBeVisible();
        }
      }
    );
  });

  describe('recorded source filters', () => {
    const select = () => screen.getByLabelText('Filter by source');
    const filter = (value: string) => fireEvent.change(select(), { target: { value } });

    it('matches the recorded source without guessing or hiding other records on reset', async () => {
      const sources = [
        'online_game',
        'human_vs_ai',
        'self_play',
        'sandbox',
        'tournament',
        'manual_import',
        'cmaes_optimization',
        'soak_test',
        'mystery_import',
      ];
      const result = rows(...sources.map((_, i) => 'game' + i), 'missing');
      sources.forEach((source, i) => {
        result.games[i].source = source;
      });
      list.mockResolvedValueOnce(result);
      await act(async () => {
        render(panel());
      });
      expect(screen.getByRole('option', { name: 'Online game' })).toHaveValue('online_game');
      expect(screen.getByRole('option', { name: 'Human vs AI' })).toHaveValue('human_vs_ai');
      expect(screen.getByRole('option', { name: /mystery_import/ })).toHaveValue('mystery_import');
      sources.forEach((source, i) => {
        filter(source);
        expect(select()).toHaveValue(source);
        expect(screen.getByText('game' + i)).toBeVisible();
        expect(screen.getAllByText(/^game\d$/)).toHaveLength(1);
        expect(screen.queryByText('missing')).toBeNull();
      });
      filter('');
      expect(screen.getByText('missing')).toBeVisible();
      expect(screen.getAllByText(/^game\d$/)).toHaveLength(sources.length);
      expect(list).toHaveBeenCalledTimes(1);
    });

    it('resets pagination and offers a custom source only once for the current viewer', async () => {
      const result = rows(...Array.from({ length: 12 }, (_, i) => 'item' + i));
      result.games[0].source = 'human_vs_ai';
      result.games[1].source = result.games[11].source = 'external_test';
      list.mockResolvedValueOnce(result);
      const view = render(panel());
      await screen.findByText('item0');
      fireEvent.click(screen.getByLabelText('Next page'));
      expect(screen.getByText('item11')).toBeVisible();
      filter('human_vs_ai');
      expect(screen.getByText('item0')).toBeVisible();
      expect(screen.queryByText('item11')).toBeNull();
      expect(screen.getAllByRole('option', { name: /external_test/ })).toHaveLength(1);
      mockUserId = 'other';
      await act(async () => {
        view.rerender(panel());
      });
      expect(select()).toHaveValue('');
      expect(screen.queryByRole('option', { name: /external_test/ })).toBeNull();
    });
  });

  it.each([
    ['another history', 'different', 'listed', 'completed'],
    ['another room', 'listed', 'different', 'completed'],
    ['a live room', 'listed', 'listed', 'active'],
  ] as const)(
    'does not flag the list as changed based on %s',
    async (_, historyId, detailsId, status) => {
      const page = rows('listed');
      const game = page.games[0];
      game.moveCount = 0;
      list.mockResolvedValueOnce(page);
      jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
        gameId: historyId,
        moves: [],
        totalMoves: 0,
      });
      jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
        ...game,
        id: detailsId,
        status,
        boardType: 'square8',
        maxPlayers: 4,
        isRated: false,
        allowSpectators: false,
        updatedAt: game.createdAt,
        players: [{ id: 'player', username: 'First', rating: 1200 }],
      });
      render(panel());
      const row = await screen.findByText(game.id);
      await act(async () => {
        fireEvent.click(row);
      });
      expect(screen.getByRole('alert')).toHaveTextContent(/does not match the selected game/i);
      expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
      expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
      expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
    }
  );

  it.each([
    ['hex8', { moveCount: 2 }, 1, 2, /move count/i],
    ['square8', { moveCount: 1 }, 0, 2, /move count/i],
    ['hex8', { moveCount: 0 }, 1, 2, /move count/i],
    ['square8', { boardType: 'square19' }, 1, 2, /board/i],
    ['hexagonal', { boardType: 'hex8' }, 1, 2, /board/i],
    ['square8', { maxPlayers: 3 }, 1, 2, /seat/i],
    ['hex8', { maxPlayers: 2 }, 1, 4, /seat/i],
  ] as const)(
    'refreshes a stale %s replay row %j for %i moves and %i seats',
    async (boardType, listed, actual, maxPlayers, message) => {
      const stale = rows('changed');
      const current = rows('changed');
      const game = current.games[0];
      Object.assign(game, { boardType, moveCount: actual, maxPlayers });
      Object.assign(stale.games[0], game, listed);
      // Refresh goes to page one even when the player can load older games.
      if (boardType === 'hex8' && actual === 1) {
        stale.games.push(...rows(...Array.from({ length: 99 }, (_, i) => 'g' + i)).games);
        stale.pagination.total = 101;
        stale.pagination.hasMore = true;
      }
      list.mockResolvedValueOnce(stale).mockResolvedValueOnce(current);
      const details = {
        ...game,
        isRated: false,
        allowSpectators: false,
        updatedAt: game.createdAt,
        players: [{ id: 'player', username: 'First', rating: 1200 }],
      };
      const history = {
        gameId: game.id,
        totalMoves: actual,
        moves:
          actual === 0
            ? []
            : [
                {
                  moveNumber: 1,
                  playerId: 'player',
                  playerName: 'First',
                  moveType: 'place_ring',
                  moveData: {
                    type: 'place_ring',
                    player: 1,
                    to: boardType === 'square8' ? { x: 0, y: 0 } : { x: 0, y: 0, z: 0 },
                    placementCount: 1,
                  },
                  timestamp: game.createdAt,
                },
              ],
      };
      const detailRead = jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce(details);
      const historyRead = jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce(history);
      const animate = jest.fn();
      render(<ReplayPanel {...props} onAnimationChange={animate} />);
      const row = await screen.findByText(game.id);
      await act(async () => {
        fireEvent.click(row);
      });
      expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
      expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
      expect(animate).not.toHaveBeenCalledWith(expect.anything());
      expect(screen.queryByText('Fork')).toBeNull();
      expect(screen.getByRole('button', { name: 'Refresh games' })).toBeEnabled();
      expect(screen.getByRole('alert')).toHaveTextContent(message);
      expect(list).toHaveBeenCalledTimes(1);

      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
      });
      expect(list).toHaveBeenCalledTimes(2);
      expect(screen.queryByRole('alert')).toBeNull();
      expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
      expect(list.mock.calls[1][1]?.offset).toBe(0);
      // Refresh updates the list only. It must take a new selection and a
      // fresh pair of reads to publish the corrected board.
      expect(detailRead).toHaveBeenCalledTimes(1);
      expect(historyRead).toHaveBeenCalledTimes(1);
      expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
      detailRead.mockResolvedValueOnce(details);
      historyRead.mockResolvedValueOnce(history);
      await act(async () => {
        fireEvent.click(screen.getByText(game.id));
      });
      expect(screen.getByRole('group', { name: 'Replay details' })).toBeVisible();
      expect(props.onReplayModeChange).toHaveBeenCalledWith(true);
      expect(detailRead).toHaveBeenCalledTimes(2);
      expect(historyRead).toHaveBeenCalledTimes(2);
      fireEvent.click(screen.getByText('Fork'));
      const position = props.onForkFromPosition.mock.calls[0][0];
      expect(position.boardType).toBe(boardType);
      expect(position.players).toHaveLength(maxPlayers);
      expect(position.board.stacks.size).toBe(actual);
    }
  );

  describe('matching the listed winner to the recording', () => {
    const first = { id: 'player', username: 'First', rating: 1200 };
    const second = { id: 'other', username: 'Second', rating: 1200 };
    const detailsFor = (game: UserGamesResponse['games'][number]) => ({
      ...game,
      isRated: false,
      allowSpectators: false,
      updatedAt: game.createdAt,
      players: [first, second],
    });

    it.each(['retry', 'refresh'])(
      'keeps the other stale recording recoverable after a successful retry (%s)',
      async (action) => {
        const page = rows('earlier', 'later');
        const [earlier, later] = page.games;
        earlier.moveCount = later.moveCount = 0;
        list.mockResolvedValueOnce(page);
        const read = async (game: typeof earlier, boardType = game.boardType) => {
          jest
            .mocked(gameApi.getGameDetails)
            .mockResolvedValueOnce({ ...detailsFor(game), boardType });
          jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
            gameId: game.id,
            moves: [],
            totalMoves: 0,
          });
          await act(async () => {
            fireEvent.click(screen.getByText(game.id));
          });
        };
        const refresh = () => screen.queryByRole('button', { name: 'Refresh games' });
        render(panel());
        await screen.findByText(earlier.id);

        await read(earlier, 'square8');
        await read(later, 'square19');
        expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
        expect(refresh()).toBeEnabled();
        await read(later);
        fireEvent.click(screen.getByText('Exit Replay'));
        expect(refresh()).toBeEnabled();
        expect(list).toHaveBeenCalledTimes(1);

        if (action === 'retry') {
          await read(earlier);
          fireEvent.click(screen.getByText('Exit Replay'));
          expect(list).toHaveBeenCalledTimes(1);
        } else {
          list.mockRejectedValueOnce(new Error('Offline')).mockResolvedValueOnce(rows('renewed'));
          await act(async () => {
            fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
          });
          expect(refresh()).toBeEnabled();
          expect(screen.getByText(earlier.id)).toBeVisible();
          await act(async () => {
            fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
          });
          expect(screen.getByText('renewed')).toBeVisible();
          expect(gameApi.getGameHistory).toHaveBeenCalledTimes(3);
        }
        expect(refresh()).toBeNull();
      }
    );

    it.each([
      ['square8', 2, 'opening player won on time', 1, 'timeout'],
      ['hex8', 3, 'wrong opponent', 3, 'timeout'],
      ['square8', 4, 'AI clock', 2, 'timeout'],
      ['hex8', 2, 'abandoned', 2, 'timeout'],
      ['square8', 2, 'abandoned', 1, 'resignation'],
    ] as const)(
      'rejects %s with %s seats (%s, P%s, %s) before the first move, then accepts a corrected retry',
      async (boardType, seats, problem, winner, reason) => {
        const page = rows('opening');
        const game = page.games[0];
        Object.assign(game, { boardType, maxPlayers: seats, playerCount: seats, moveCount: 0 });
        list.mockResolvedValueOnce(page);
        const details = detailsFor(game);
        const history = { gameId: game.id, moves: [], totalMoves: 0 };
        jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
          ...details,
          players: problem === 'AI clock' ? [] : details.players,
          status: problem === 'abandoned' ? 'abandoned' : 'completed',
        });
        jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
          ...history,
          result: { reason, winner },
        });
        const animate = jest.fn();
        render(<ReplayPanel {...props} onAnimationChange={animate} />);
        const row = await screen.findByText(game.id);
        await act(async () => {
          fireEvent.click(row);
        });
        expect(screen.getByRole('alert')).toHaveTextContent(reason);
        expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
        expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
        expect(animate).not.toHaveBeenCalledWith(expect.anything());
        expect(screen.queryByText('Fork')).toBeNull();

        const corrected = reason === 'resignation' ? winner : 2;
        jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce(details);
        jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
          ...history,
          result: { reason, winner: corrected },
        });
        await act(async () => {
          fireEvent.click(screen.getByText(game.id));
        });
        expect(screen.queryByRole('alert')).toBeNull();
        expect(screen.getByText('P' + corrected + ' won · ' + reason)).toBeVisible();
        expect(props.onStateChange).toHaveBeenLastCalledWith(
          expect.objectContaining({
            boardType,
            winner: corrected,
            gameStatus: 'completed',
            moveHistory: [],
          })
        );
      }
    );

    it.each([
      ['square8', 2, 'expired seat won', 2],
      ['hex8', 3, 'wrong opponent won', 3],
      ['square8', 4, 'AI clock expired', 1],
      ['hex8', 2, 'abandoned', 1],
    ] as const)(
      'checks the running clock after a full turn on %s with %i seats (%s)',
      async (boardType, seats, problem, winner) => {
        const page = rows('handoff');
        const game = page.games[0];
        Object.assign(game, { boardType, maxPlayers: seats, playerCount: seats, moveCount: 4 });
        list.mockResolvedValueOnce(page);
        const [from, to] =
          boardType === 'hex8'
            ? [
                { x: 0, y: 0, z: 0 },
                { x: 1, y: 0, z: -1 },
              ]
            : [
                { x: 3, y: 3 },
                { x: 4, y: 3 },
              ];
        const moves = [
          { type: 'place_ring', player: 1, to: from, placementCount: 1 },
          { type: 'move_stack', player: 1, from, to },
          { type: 'no_line_action', player: 1 },
          { type: 'no_territory_action', player: 1 },
        ].map((moveData, index) => ({
          moveNumber: index + 1,
          playerId: first.id,
          playerName: first.username,
          moveType: moveData.type,
          moveData,
          timestamp: game.createdAt,
        }));
        const history = { gameId: game.id, totalMoves: moves.length, moves };
        const details = detailsFor(game);
        jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
          ...details,
          players: problem === 'AI clock expired' ? [first] : details.players,
          status: problem === 'abandoned' ? 'abandoned' : 'completed',
        });
        jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
          ...history,
          result: { reason: 'timeout', winner },
        });
        const animate = jest.fn();
        render(<ReplayPanel {...props} onAnimationChange={animate} />);
        const row = await screen.findByText(game.id);
        await act(async () => {
          fireEvent.click(row);
        });
        expect(screen.getByRole('alert')).toHaveTextContent(/timeout/i);
        expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
        expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
        expect(animate).not.toHaveBeenCalledWith(expect.anything());

        jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce(details);
        jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
          ...history,
          result: { reason: 'timeout', winner: 1 },
        });
        await act(async () => {
          fireEvent.click(screen.getByText(game.id));
        });
        expect(screen.getByText('P1 won · timeout')).toBeVisible();
        expect(props.onStateChange).toHaveBeenLastCalledWith(
          expect.objectContaining({ currentPlayer: 2, winner: 1, gameStatus: 'completed' })
        );
        // The clock ended on the last frame. P1 can still play on an earlier one.
        fireEvent.keyDown(window, { key: 'Home' });
        expect(props.onStateChange).toHaveBeenLastCalledWith(
          expect.objectContaining({ currentPlayer: 1, gameStatus: 'active' })
        );
        expect(screen.queryByRole('alert')).toBeNull();
      }
    );

    it('does not expire the survivor again after a recorded departure', async () => {
      const page = rows('clock');
      const game = page.games[0];
      Object.assign(game, { boardType: 'square8', moveCount: 1 });
      list.mockResolvedValueOnce(page);
      jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce(detailsFor(game));
      jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
        gameId: game.id,
        totalMoves: 1,
        moves: [
          {
            moveNumber: 1,
            playerId: first.id,
            playerName: first.username,
            moveType: 'timeout',
            moveData: { type: 'timeout', player: 1 },
            timestamp: game.createdAt,
          },
        ],
        rulesOptions: { turnProtocol: 'explicit-v2', departureProtocol: 'r185-v1' },
        result: { reason: 'timeout', winner: 2 },
      });
      render(panel());
      fireEvent.click(await screen.findByText(game.id));
      expect(await screen.findByText('P2 won · timeout')).toBeVisible();
      expect(props.onStateChange).toHaveBeenLastCalledWith(
        expect.objectContaining({ currentPlayer: 2, winner: 2, gameStatus: 'completed' })
      );
    });

    it.each([
      ['another bot seat', { winnerSeat: 3 }, 4, 3, false],
      ['no winner instead of a bot', { winnerSeat: 3 }, null, 3, false],
      ['a different account', { winnerId: first.id }, 2, 1, false],
      ['no winner instead of a person', { winnerId: first.id }, null, 1, false],
      ['a different seated account without a winner profile', { winnerId: first.id }, 2, 1, true],
      ['a bot instead of a seated person', { winnerId: first.id }, 3, 1, true],
    ] as const)(
      'keeps %s off the board until a matching retry',
      async (_, listed, wrong, right, omitProfile) => {
        const page = rows('contest');
        const game = page.games[0];
        Object.assign(game, { ...listed, moveCount: 0, maxPlayers: 4, playerCount: 4 });
        list.mockResolvedValueOnce(page);
        const queue = (winner: number | null) => {
          const details = detailsFor(game);
          jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
            ...details,
            winner: winner && !omitProfile ? (details.players[winner - 1] ?? null) : null,
          });
          jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
            gameId: game.id,
            moves: [],
            totalMoves: 0,
            // A resignation can be off turn. A timeout would constrain the winner.
            result: { reason: winner ? 'resignation' : 'abandonment', winner },
          });
        };
        queue(wrong);
        const animate = jest.fn();
        render(<ReplayPanel {...props} onAnimationChange={animate} />);
        const row = await screen.findByText(game.id);
        await act(async () => {
          fireEvent.click(row);
        });
        expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
        expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
        expect(animate).not.toHaveBeenCalledWith(expect.anything());
        expect(screen.queryByRole('group', { name: 'Replay details' })).toBeNull();
        expect(screen.getByRole('alert')).toHaveTextContent(/winner/i);
        expect(props.onForkFromPosition).not.toHaveBeenCalled();
        expect(screen.queryByRole('button', { name: /fork/i })).toBeNull();
        expect(screen.getByRole('button', { name: 'Refresh games' })).toBeEnabled();
        queue(right);
        await act(async () => {
          fireEvent.click(screen.getByText(game.id));
        });
        expect(screen.getByText('P' + right + ' won · resignation')).toBeVisible();
        expect(screen.queryByRole('alert')).toBeNull();
        fireEvent.click(screen.getByText('Exit Replay'));
        expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
        expect(list).toHaveBeenCalledTimes(1);
      }
    );

    it.each([
      ['a timeout', { outcome: 'timeout' }, 'resignation'],
      ['a resignation', { resultReason: 'resignation' }, 'timeout'],
      [
        'a contradictory second reason',
        { outcome: 'timeout', resultReason: 'resignation' },
        'timeout',
      ],
      ['a legacy LPS win', { outcome: 'lps' }, 'timeout'],
      ['a tiebreak win', { outcome: 'draw', resultReason: 'game_completed' }, 'resignation'],
    ] as const)(
      'keeps the previous board when the list shows %s for the same winner and moves',
      async (_, listed, reason) => {
        const stale = rows('mismatch');
        const fresh = rows('mismatch');
        for (const page of [stale, fresh]) {
          Object.assign(page.games[0], { winnerId: second.id, winnerSeat: 2, moveCount: 1 });
        }
        Object.assign(stale.games[0], listed);
        fresh.games[0].resultReason = reason;
        list.mockResolvedValueOnce(stale).mockResolvedValueOnce(fresh);
        const game = fresh.games[0];
        const queue = () => {
          jest
            .mocked(gameApi.getGameDetails)
            .mockResolvedValueOnce({ ...detailsFor(game), winner: second });
          jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
            gameId: game.id,
            moves: [
              {
                moveNumber: 1,
                playerId: first.id,
                playerName: first.username,
                moveType: 'place_ring',
                moveData: {
                  type: 'place_ring',
                  player: 1,
                  to: { x: 0, y: 0, z: 0 },
                  placementCount: 1,
                },
                timestamp: game.createdAt,
              },
            ],
            totalMoves: 1,
            result: { reason, winner: 2 },
          });
        };
        const animate = jest.fn();
        queue();
        render(<ReplayPanel {...props} onAnimationChange={animate} />);
        const row = await screen.findByText(game.id);
        await act(async () => {
          fireEvent.click(row);
        });
        expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
        expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
        expect(animate).not.toHaveBeenCalledWith(expect.anything());
        expect(screen.queryByRole('group', { name: 'Replay details' })).toBeNull();
        expect(screen.getByRole('alert')).toHaveTextContent(/ending/i);
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
        });
        queue();
        await act(async () => {
          fireEvent.click(screen.getByText(game.id));
        });
        expect(screen.getByText('P2 won · ' + reason)).toBeVisible();
        expect(props.onStateChange).toHaveBeenLastCalledWith(
          expect.objectContaining({ winner: 2 })
        );
        expect(screen.queryByRole('alert')).toBeNull();
      }
    );

    it('does not fill in a missing history result from the list', async () => {
      const page = rows('legacy');
      const game = page.games[0];
      Object.assign(game, { moveCount: 0, winnerId: first.id, winnerSeat: 1 });
      list.mockResolvedValueOnce(page);
      jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
        ...detailsFor(game),
        winner: first,
      });
      jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
        gameId: game.id,
        moves: [],
        totalMoves: 0,
      });
      render(panel());
      const row = await screen.findByText(game.id);
      await act(async () => {
        fireEvent.click(row);
      });
      const summary = screen.getByRole('group', { name: 'Replay details' });
      expect(summary).toHaveTextContent('Result unavailable');
      expect(summary).not.toHaveTextContent(/won|draw/i);
      expect(screen.queryByRole('alert')).toBeNull();
    });

    it.each(['seat', 'profile'])(
      'compares the final seat after a swap with an omitted winner %s',
      async (missing) => {
        const moves = [
          { type: 'place_ring', player: 1, to: { x: 4, y: 6 }, placementCount: 1 },
          { type: 'move_stack', player: 1, from: { x: 4, y: 6 }, to: { x: 2, y: 4 } },
          { type: 'no_line_action', player: 1 },
          { type: 'no_territory_action', player: 1 },
          { type: 'swap_sides', player: 2 },
        ].map((moveData, i) => ({
          moveNumber: i + 1,
          playerId: moveData.player === 1 ? first.id : second.id,
          playerName: moveData.player === 1 ? first.username : second.username,
          moveType: moveData.type,
          moveData,
          timestamp: '2026-01-01T00:00:00Z',
        }));
        const stale = rows('swapped');
        const fresh = rows('swapped');
        for (const page of [stale, fresh]) {
          Object.assign(page.games[0], {
            boardType: 'square8',
            moveCount: moves.length,
            // The swap changes who owns the running seat, not which clock is up.
            winnerId: second.id,
            winnerSeat: page === stale ? 2 : 1,
          });
        }
        list.mockResolvedValueOnce(stale).mockResolvedValueOnce(fresh);
        const game = fresh.games[0];
        const queue = () => {
          jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
            ...detailsFor(game),
            winner: missing === 'profile' ? null : second,
          });
          jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
            gameId: game.id,
            moves,
            totalMoves: moves.length,
            rulesOptions: { swapRuleEnabled: true },
            result: { reason: 'timeout', ...(missing === 'profile' ? { winner: 1 } : {}) },
          });
        };
        queue();
        render(panel());
        const row = await screen.findByText(game.id);
        await act(async () => {
          fireEvent.click(row);
        });
        expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
        expect(screen.getByRole('alert')).toHaveTextContent(/winner/i);
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
        });
        queue();
        await act(async () => {
          fireEvent.click(screen.getByText(game.id));
        });
        expect(screen.getByText('P1 won · timeout')).toBeVisible();
        expect(props.onStateChange).toHaveBeenLastCalledWith(
          expect.objectContaining({ currentPlayer: 2, winner: 1 })
        );
      }
    );
  });

  it('never opens a replay on a conflicting winner and accepts corrected history on retry', async () => {
    const page = rows('contest');
    const game = page.games[0];
    game.moveCount = 0;
    list.mockResolvedValueOnce(page);
    const second = { id: 'other', username: 'Second', rating: 1200 };
    const details = {
      ...game,
      isRated: false,
      allowSpectators: false,
      updatedAt: game.createdAt,
      players: [{ id: 'player', username: 'First', rating: 1200 }, second],
      winner: second,
    };
    const recording = { gameId: game.id, moves: [], totalMoves: 0 };
    jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce(details);
    jest
      .mocked(gameApi.getGameHistory)
      .mockResolvedValueOnce({ ...recording, result: { reason: 'timeout', winner: null } });
    render(panel());
    const row = await screen.findByText(game.id);
    await act(async () => {
      fireEvent.click(row);
    });
    expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
    expect(props.onStateChange).not.toHaveBeenCalledWith(expect.anything());
    expect(screen.getByRole('alert')).toHaveTextContent(/inconsistent replay winner/i);
    jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce(details);
    jest
      .mocked(gameApi.getGameHistory)
      .mockResolvedValueOnce({ ...recording, result: { reason: 'timeout', winner: 2 } });
    await act(async () => {
      fireEvent.click(screen.getByText(game.id));
    });
    expect(props.onReplayModeChange).toHaveBeenCalledWith(true);
    expect(screen.getByText('P2 won · timeout')).toBeVisible();
  });

  describe('completed game filters', () => {
    it('keeps hex8 separate from the large hex and both square boards', async () => {
      const response = rows('small', 'large', 'square', 'big');
      response.games[1].boardType = 'hexagonal';
      response.games[2].boardType = 'square8';
      response.games[3].boardType = 'square19';
      list.mockResolvedValueOnce(response);
      await act(async () => {
        render(panel());
      });
      const filter = screen.getByLabelText('Filter by board type');
      expect(screen.getByRole('option', { name: 'Hex 8' })).toHaveValue('hex8');
      for (const game of response.games) {
        fireEvent.change(filter, { target: { value: game.boardType } });
        expect(screen.getByText(game.id)).toBeVisible();
        for (const other of response.games.filter((g) => g.id !== game.id)) {
          expect(screen.queryByText(other.id)).toBeNull();
        }
      }
      fireEvent.change(filter, { target: { value: '' } });
      expect(screen.getByRole('button', { name: /small.*Hex 8/ })).toBeVisible();
      expect(list).toHaveBeenCalledTimes(1);
    });

    it.each([
      ['territory', 'territory_control', 'territory', 'Territory'],
      ['stalemate', 'game_completed', 'stalemate', 'Stalemate'],
      ['last_player_standing', 'last_player_standing', 'lps', 'LPS'],
    ])(
      'matches both spellings of %s without rewriting the result',
      async (value, standard, legacy, label) => {
        const response = rows('saved', 'old', 'other');
        response.games[0].outcome = standard;
        response.games[1].resultReason = legacy;
        response.games[2].outcome = 'ring_elimination';
        list.mockResolvedValueOnce(response);
        await act(async () => {
          render(panel());
        });
        fireEvent.change(screen.getByLabelText('Filter by outcome'), { target: { value } });
        for (const id of ['saved', 'old']) {
          expect(screen.getByRole('button', { name: new RegExp(id + '.*' + label) })).toBeVisible();
        }
        expect(screen.queryByText('other')).toBeNull();
        expect(response.games[0].outcome).toBe(standard);
        expect(response.games[1].resultReason).toBe(legacy);
      }
    );

    it.each([
      { label: 'winning seat', winner: { winnerSeat: 2, outcome: 'draw' }, seat: true },
      {
        label: 'winning account',
        winner: { winnerId: 'player', resultReason: 'draw' },
        seat: false,
      },
    ])(
      'never labels a $label as a draw when the detailed ending is missing',
      async ({ winner, seat }) => {
        const data = rows('legacy', 'plain');
        Object.assign(data.games[0], winner);
        data.games[1].outcome = 'draw';
        const before = JSON.stringify(data);
        list.mockResolvedValueOnce(data);
        await act(async () => {
          render(panel());
        });
        const row = screen.getByRole('button', { name: /legacy/ });
        expect(row).not.toHaveTextContent(/Draw|Stalemate/);
        if (seat) expect(row).toHaveTextContent('P2 won');
        else expect(row).not.toHaveTextContent(/P[1-4] won/);
        expect(screen.getByRole('button', { name: /plain.*Draw/ })).toBeVisible();
        fireEvent.change(screen.getByLabelText('Filter by outcome'), { target: { value: 'draw' } });
        expect(screen.queryByText('legacy')).toBeNull();
        expect(screen.getByText('plain')).toBeVisible();
        expect(JSON.stringify(data)).toBe(before);
        expect(list).toHaveBeenCalledTimes(1);
      }
    );

    it.each([
      { resultReason: 'game_completed' },
      { outcome: 'game_completed', resultReason: 'game_completed' },
    ])('finds winnerless completions in Draw and Stalemate with %j', async (ending) => {
      const data = rows('tied', 'account', 'bot', 'other', 'missing');
      Object.assign(data.games[0], ending);
      Object.assign(data.games[1], ending, { winnerId: 'player' });
      Object.assign(data.games[2], ending, { winnerSeat: 2 });
      data.games[3].outcome = 'abandonment';
      const before = JSON.stringify(data);
      list.mockResolvedValueOnce(data);
      await act(async () => {
        render(panel());
      });
      const filter = screen.getByLabelText('Filter by outcome');
      fireEvent.change(filter, { target: { value: 'draw' } });
      expect(screen.getByRole('button', { name: /tied.*Stalemate/ })).toBeVisible();
      for (const id of ['account', 'bot', 'other', 'missing']) {
        expect(screen.queryByText(id)).not.toBeInTheDocument();
      }
      fireEvent.change(filter, { target: { value: 'stalemate' } });
      expect(screen.getByText('tied')).toBeVisible();
      expect(screen.getByText('account')).toBeVisible();
      expect(screen.getByRole('button', { name: /bot.*P2 won.*Stalemate/ })).toBeVisible();
      expect(JSON.stringify(data)).toBe(before);
      expect(list).toHaveBeenCalledTimes(1);
    });

    it('keeps an unknown outcome with a draw category out of confirmed draws', async () => {
      const data = rows('unknown', 'damaged', 'ordinary');
      Object.assign(data.games[0], { outcome: 'draw', outcomeAvailable: false });
      Object.assign(data.games[1], {
        outcome: 'draw',
        resultReason: 'game_completed',
        outcomeAvailable: false,
      });
      data.games[2].resultReason = 'draw';
      list.mockResolvedValueOnce(data);
      await act(async () => {
        render(panel());
      });
      expect(screen.getByRole('button', { name: /unknown/ })).not.toHaveTextContent('Draw');
      fireEvent.change(screen.getByLabelText('Filter by outcome'), { target: { value: 'draw' } });
      expect(screen.getByText('ordinary')).toBeVisible();
      expect(screen.queryByText('unknown')).not.toBeInTheDocument();
      expect(screen.queryByText('damaged')).not.toBeInTheDocument();
    });

    it('uses the recorded stalemate reason without confusing plain draws or losing the winner', async () => {
      const data = rows('human', 'bot', 'neutral', 'ordinary', 'details');
      Object.assign(data.games[0], {
        outcome: 'draw',
        resultReason: 'game_completed',
        winnerId: 'player',
        winnerSeat: 1,
      });
      Object.assign(data.games[1], {
        outcome: 'draw',
        resultReason: 'game_completed',
        winnerId: null,
        winnerSeat: 2,
      });
      Object.assign(data.games[2], { outcome: 'draw', resultReason: 'game_completed' });
      data.games[3].outcome = 'draw';
      data.games[4].resultReason = 'game_completed';
      const before = JSON.stringify(data);
      list.mockResolvedValueOnce(data);
      await act(async () => {
        render(panel());
      });
      const filter = screen.getByLabelText('Filter by outcome');
      fireEvent.change(filter, { target: { value: 'stalemate' } });
      expect(screen.getByRole('button', { name: /human.*P1 won.*Stalemate/ })).toBeVisible();
      expect(screen.getByRole('button', { name: /bot.*P2 won.*Stalemate/ })).toBeVisible();
      expect(screen.getByRole('button', { name: /neutral.*Stalemate/ })).toBeVisible();
      expect(screen.getByRole('button', { name: /details.*Stalemate/ })).toBeVisible();
      expect(screen.queryByText('ordinary')).not.toBeInTheDocument();
      fireEvent.change(filter, { target: { value: 'draw' } });
      expect(screen.getByText('ordinary')).toBeVisible();
      expect(screen.getByText('neutral')).toBeVisible();
      expect(screen.queryByText('human')).not.toBeInTheDocument();
      expect(screen.queryByText('bot')).not.toBeInTheDocument();
      expect(JSON.stringify(data)).toBe(before);
      expect(list).toHaveBeenCalledTimes(1);
    });

    it.each(['timeout', 'resignation', 'draw', 'abandonment'])(
      'can isolate the recorded %s outcome',
      async (outcome) => {
        const response = rows('selected', 'other');
        response.games[0].outcome = outcome;
        list.mockResolvedValueOnce(response);
        await act(async () => {
          render(panel());
        });
        fireEvent.change(screen.getByLabelText('Filter by outcome'), {
          target: { value: outcome },
        });
        expect(screen.getByText('selected')).toBeVisible();
        expect(screen.queryByText('other')).toBeNull();
      }
    );
  });

  describe('keyboard focus while switching between the browser and playback', () => {
    const secondRow = () => screen.getByRole('button', { name: /^second / });

    async function beginRead() {
      const page = rows('first', 'second');
      page.games[1].moveCount = 0;
      list.mockResolvedValueOnce(page);
      const game = page.games[1];
      let finish!: () => void;
      let fail!: () => void;
      jest.mocked(gameApi.getGameHistory).mockReturnValueOnce(
        new Promise((resolve, reject) => {
          fail = () => reject(new Error('Recording unavailable'));
          finish = () =>
            resolve({
              gameId: game.id,
              moves: [],
              totalMoves: 0,
              result: { reason: 'abandonment' },
            });
        })
      );
      jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
        ...game,
        isRated: false,
        allowSpectators: false,
        players: [
          { id: 'player', username: 'First', rating: 1200 },
          { id: 'other', username: 'Second', rating: 1200 },
        ],
        updatedAt: game.createdAt,
      });
      const view = render(<ReplayPanel {...props} hostInReplayMode={false} />);
      await screen.findByText('second');
      secondRow().focus();
      fireEvent.click(secondRow());
      return { finish, fail, view };
    }

    async function replyBehindControls(opener: HTMLElement, reply: () => void) {
      opener.focus();
      const help = render(<BoardControlsOverlay mode="sandbox" onClose={jest.fn()} />);
      const close = screen.getByLabelText('Close board controls');
      expect(close).toHaveFocus();
      await act(async () => reply());
      expect(close).toHaveFocus();
      help.unmount();
    }

    it('returns from board controls to the replay that replaced its selected row', async () => {
      const { finish } = await beginRead();
      await replyBehindControls(secondRow(), finish);
      expect(screen.getByRole('group', { name: 'Replay details' })).toHaveFocus();
    });

    it('returns from board controls to the row when a failed read removes Cancel', async () => {
      const { fail } = await beginRead();
      await replyBehindControls(screen.getByLabelText('Cancel loading replay'), fail);
      expect(secondRow()).toHaveFocus();
    });

    it('keeps a surviving filter as the return target on failure', async () => {
      const { fail } = await beginRead();
      const filter = screen.getByLabelText('Filter by board type');
      await replyBehindControls(filter, fail);
      expect(filter).toHaveFocus();
    });

    it('keeps the panel header as the return target when a recording loads', async () => {
      const { finish } = await beginRead();
      const header = screen.getByRole('button', { name: /Game Replay/ });
      await replyBehindControls(header, finish);
      expect(header).toHaveFocus();
    });

    it('does not restart a replay request on held Enter during selection or cancellation', async () => {
      const user = userEvent.setup();
      const { finish } = await beginRead();
      const repeat = { key: 'Enter', repeat: true };
      expect(fireEvent.keyDown(secondRow(), repeat)).toBe(false);
      const cancel = screen.getByRole('button', { name: 'Cancel loading replay' });
      cancel.focus();
      await user.keyboard('{Enter}');
      expect(secondRow()).toHaveFocus();
      expect(fireEvent.keyDown(secondRow(), repeat)).toBe(false);
      await act(async () => finish());
      expect(gameApi.getGameHistory).toHaveBeenCalledTimes(1);
      expect(gameApi.getGameDetails).toHaveBeenCalledTimes(1);
      expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);

      jest.mocked(gameApi.getGameHistory).mockRejectedValueOnce(new Error('Recording unavailable'));
      await user.keyboard('{Enter}');
      expect(await screen.findByRole('alert')).toHaveTextContent('Recording unavailable');
      expect(gameApi.getGameHistory).toHaveBeenCalledTimes(2);
    });

    it('keeps a single header toggle when Enter repeats after collapse', async () => {
      const user = userEvent.setup();
      render(panel());
      await screen.findByText('second');
      const header = screen.getByRole('button', { name: /Game Replay/ });
      header.focus();
      await user.keyboard('{Enter}');
      expect(header).toHaveAttribute('aria-expanded', 'false');
      expect(fireEvent.keyDown(header, { key: 'Enter', repeat: true })).toBe(false);
      await user.keyboard('[Space]');
      expect(header).toHaveAttribute('aria-expanded', 'true');
    });

    it('returns to the same game when the Cancel button disappears', async () => {
      const { finish } = await beginRead();
      const cancel = screen.getByRole('button', { name: 'Cancel loading replay' });
      cancel.focus();
      fireEvent.click(cancel);
      await act(async () => finish());
      expect(secondRow()).toHaveFocus();
      expect(props.onReplayModeChange).not.toHaveBeenCalledWith(true);
    });

    it('returns focus for retry if the request fails while Cancel has focus', async () => {
      const { fail } = await beginRead();
      screen.getByRole('button', { name: 'Cancel loading replay' }).focus();
      await act(async () => fail());
      expect(screen.getByRole('alert')).toHaveTextContent('Recording unavailable');
      expect(secondRow()).toHaveFocus();
    });

    it('restores the row when a broken recording closes the controls', async () => {
      const { finish } = await beginRead();
      screen.getByRole('button', { name: 'Cancel loading replay' }).focus();
      const reconstruct = jest
        .spyOn(replayHelpers, 'reconstructStateAtMove')
        .mockImplementationOnce(() => {
          throw new Error('Cannot replay move 1.');
        });
      const log = jest.spyOn(console, 'error').mockImplementation(() => {});
      try {
        await act(async () => finish());
        expect(screen.getByRole('alert')).toHaveTextContent('Cannot replay move 1.');
        expect(secondRow()).toHaveFocus();
      } finally {
        reconstruct.mockRestore();
        log.mockRestore();
      }
    });

    it('keeps the replay open when Escape repeats after closing board controls', async () => {
      const { finish } = await beginRead();
      await act(async () => finish());
      const details = screen.getByRole('group', { name: 'Replay details' });
      const close = jest.fn();
      const help = render(<BoardControlsOverlay mode="sandbox" onClose={close} />);
      fireEvent.keyDown(screen.getByLabelText('Close board controls'), { key: 'Escape' });
      expect(close).toHaveBeenCalledTimes(1);
      help.unmount();
      expect(details).toHaveFocus();
      fireEvent.keyDown(details, { key: 'Escape', repeat: true });
      expect(details).toHaveFocus();
      fireEvent.keyDown(details, { key: 'Escape' });
      expect(secondRow()).toHaveFocus();
    });

    it.each(['Escape', 'Exit Replay'])('restores the selected row on %s', async (action) => {
      const { finish } = await beginRead();
      await act(async () => finish());
      expect(screen.getByRole('group', { name: 'Replay details' })).toHaveFocus();
      const exit = screen.getByRole('button', { name: 'Exit Replay' });
      exit.focus();
      if (action === 'Escape') fireEvent.keyDown(exit, { key: action });
      else fireEvent.click(exit);
      expect(secondRow()).toHaveFocus();
      expect(list).toHaveBeenCalledTimes(1);
    });

    it('leaves focus outside the changing content on a late reply and host exit', async () => {
      const { finish, view } = await beginRead();
      const header = screen.getByRole('button', { name: /Game Replay/ });
      header.focus();
      await act(async () => finish());
      expect(screen.getByText('Exit Replay')).toBeVisible();
      expect(header).toHaveFocus();
      view.rerender(<ReplayPanel {...props} hostInReplayMode />);
      view.rerender(<ReplayPanel {...props} hostInReplayMode={false} />);
      expect(secondRow()).toBeVisible();
      expect(header).toHaveFocus();
    });
  });

  it('resolves the sandbox sidebar import to the file component', () => {
    expect(require.resolve('../../../src/client/components/ReplayPanel')).toMatch(
      /\/ReplayPanel\.tsx$/
    );
  });
  it('displays both real list entries and accepts a selection after a delayed response', async () => {
    const finish = pending();
    const page = render(panel());
    expect(screen.getByText('Loading games...')).toBeVisible();
    page.rerender(panel());
    await act(async () => {
      finish(rows('first', 'second'));
    });
    expect(screen.queryByText('Loading games...')).toBeNull();
    expect(screen.getByText('first')).toBeVisible();
    expect(list).toHaveBeenCalledTimes(1);
    jest.mocked(gameApi.getGameHistory).mockRejectedValueOnce(new Error('History unavailable'));
    await act(async () => {
      fireEvent.click(screen.getByText('second'));
    });
    expect(gameApi.getGameHistory).toHaveBeenCalledWith(
      'second',
      expect.any(AbortSignal),
      'player'
    );
    expect(gameApi.getGameDetails).toHaveBeenCalledWith(
      'second',
      expect.any(AbortSignal),
      'player'
    );
  });
  it.each(['empty', 'error'])(
    'settles a single %s response and retries on explicit re-expansion',
    async (outcome) => {
      if (outcome === 'empty') list.mockResolvedValueOnce(rows());
      else list.mockRejectedValueOnce(new Error('Service unavailable'));
      const page = render(panel());
      await act(async () => {
        page.rerender(panel());
      });
      expect(
        screen.getByText(outcome === 'empty' ? /No games found/ : /Service unavailable/)
      ).toBeVisible();
      expect(list).toHaveBeenCalledTimes(1);
      toggle();
      await act(async () => {
        toggle();
      });
      expect(screen.getByText('first')).toBeVisible();
      expect(list).toHaveBeenCalledTimes(2);
    }
  );
  it('drops a closed lookup and accepts its replacement', async () => {
    const stale = pending();
    render(panel());
    toggle();
    await act(async () => {
      toggle();
    });
    await act(async () => {
      stale(rows('obsolete'));
    });
    expect(list).toHaveBeenCalledTimes(2);
    expect(screen.getByText('second')).toBeVisible();
    expect(screen.queryByText('obsolete')).toBeNull();
  });

  it.each([
    { viewer: null, playing: false },
    { viewer: 'another', playing: false },
    { viewer: null, playing: true },
    { viewer: 'another', playing: true },
  ])(
    'releases the replay board before painting for $viewer (playing=$playing)',
    async ({ viewer, playing }) => {
      const page = rows('opening');
      const game = page.games[0];
      game.moveCount = 1;
      list.mockResolvedValueOnce(page);
      jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
        ...game,
        isRated: false,
        allowSpectators: true,
        updatedAt: game.createdAt,
        players: [{ id: 'player', username: 'First', rating: 1200 }],
      });
      jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
        gameId: game.id,
        totalMoves: 1,
        moves: [
          {
            moveNumber: 1,
            playerId: 'player',
            playerName: 'First',
            moveType: 'place_ring',
            moveData: {
              type: 'place_ring',
              player: 1,
              to: { x: 0, y: 0, z: 0 },
              placementCount: 1,
            },
            timestamp: game.createdAt,
          },
        ],
      });

      const animate = jest.fn();
      const layout = jest.fn();
      function Host() {
        useLayoutEffect(() => {
          layout(
            props.onStateChange.mock.lastCall?.[0],
            props.onReplayModeChange.mock.lastCall?.[0],
            animate.mock.lastCall?.[0]
          );
        });
        return <ReplayPanel {...props} onAnimationChange={animate} />;
      }
      const view = render(<Host />);
      const row = await screen.findByText(game.id);
      await act(async () => {
        fireEvent.click(row);
      });
      view.rerender(<Host />);
      expect(screen.getByText('Fork')).toBeVisible();
      expect(layout).toHaveBeenLastCalledWith(
        expect.objectContaining({ boardType: 'hex8' }),
        true,
        expect.objectContaining({ type: 'place' })
      );

      jest.useFakeTimers();
      try {
        if (playing) {
          fireEvent.click(screen.getByLabelText('Play'));
          view.rerender(<Host />);
          expect(screen.getByLabelText('Pause')).toBeVisible();
        }
        mockUserId = viewer;
        await act(async () => {
          view.rerender(<Host />);
        });
        expect(layout).toHaveBeenLastCalledWith(null, false, null);
        expect(screen.queryByText('Fork')).toBeNull();
        const animationCount = animate.mock.calls.length;
        act(() => {
          jest.advanceTimersByTime(2000);
        });
        expect(animate).toHaveBeenCalledTimes(animationCount);
        expect(props.onStateChange).toHaveBeenLastCalledWith(null);
        expect(props.onReplayModeChange).toHaveBeenLastCalledWith(false);
        expect(animate).toHaveBeenLastCalledWith(null);
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it('retains a nonempty list on reopen until the viewer changes', async () => {
    const page = render(panel());
    await act(async () => {
      page.rerender(panel());
    });
    toggle();
    toggle();
    expect(screen.getByText('first')).toBeVisible();
    expect(list).toHaveBeenCalledTimes(1);
    mockUserId = 'other';
    const finish = pending();
    page.rerender(panel());
    expect(screen.queryByText('first')).toBeNull();
    expect(list).toHaveBeenLastCalledWith(
      'other',
      expect.objectContaining({ status: 'completed' }),
      'other'
    );
    await act(async () => {
      finish(rows('new'));
    });
    expect(screen.getByText('new')).toBeVisible();
  });
  it.each(['unmount', 'sign out'])('replay read lifetime ends on %s', async (reason) => {
    const page = render(panel());
    jest.mocked(gameApi.getGameHistory).mockReturnValueOnce(new Promise(() => {}));
    jest.mocked(gameApi.getGameDetails).mockReturnValueOnce(new Promise(() => {}));
    fireEvent.click(await screen.findByText('second'));
    const signal = jest.mocked(gameApi.getGameHistory).mock.calls[0][1];
    expect(signal?.aborted).toBe(false);
    expect(jest.mocked(gameApi.getGameDetails).mock.calls[0][1] === signal).toBe(true);
    if (reason === 'unmount') page.unmount();
    else {
      mockUserId = null;
      page.rerender(panel());
    }
    expect(signal?.aborted).toBe(true);
  });

  it('discards a signed-out lookup and ignores a final response after unmount', async () => {
    const old = pending();
    const page = render(panel());
    mockUserId = null;
    page.rerender(panel());
    await act(async () => {
      old(rows('old'));
    });
    expect(screen.getByText(/Log in to view/)).toBeVisible();
    expect(screen.queryByText('old')).toBeNull();
    const last = pending();
    mockUserId = 'fresh';
    page.rerender(panel());
    expect(list).toHaveBeenCalledTimes(2);
    page.unmount();
    jest.clearAllMocks();
    await act(async () => {
      last(rows('departed'));
    });
    expect(props.onStateChange).not.toHaveBeenCalled();
    expect(props.onReplayModeChange).not.toHaveBeenCalled();
  });
});
