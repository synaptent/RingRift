import { act, renderHook } from '@testing-library/react';
import { restoreRecording } from '../../../src/client/hooks/useSandboxPersistence';
import { useUnfinishedGame } from '../../../src/client/hooks/useUnfinishedGame';
import {
  dropUnfinishedGame,
  keepUnfinishedGame,
  readUnfinishedGame,
} from '../../../src/client/sandbox/unfinishedGame';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import type { BoardType, GameState } from '../../../src/shared/types/game';

const KEY = 'ringrift:unfinished-game';
const handler = { requestChoice: jest.fn() };

async function startedGame(boardType: BoardType = 'square8') {
  const engine = new ClientSandboxEngine({
    config: {
      boardType,
      numPlayers: 2,
      playerKinds: ['human', 'ai'],
      aiDifficulties: [4, 3],
      rulesOptions: rulesForNewGame(boardType, 2, undefined),
    },
    interactionHandler: handler as never,
  });
  const opening = structuredClone(engine.getGameState()) as GameState;
  await engine.tryPlaceRings({ x: 0, y: 0, ...(boardType === 'hex8' && { z: 0 }) }, 2);
  return { engine, opening, state: engine.getGameState() };
}

beforeEach(() => localStorage.clear());

describe('the unfinished local game', () => {
  it.each(['square8', 'hex8'] as const)('comes back with moves and Undo on %s', async (board) => {
    const { engine, opening, state } = await startedGame(board);
    expect(state.moveHistory.length).toBeGreaterThan(0);
    const clock = {
      initialTimeMs: 900_000,
      incrementMs: 10_000,
      times: { 1: 871_500, 2: 900_000 },
    };
    expect(
      keepUnfinishedGame(state, opening, {
        board: engine,
        accountId: null,
        clock,
        levelOf: (n) => engine.getAIDifficulty(n),
      })
    ).toBe(true);

    const kept = readUnfinishedGame(null)!;
    expect(kept).toMatchObject({
      gameId: state.id,
      boardType: board,
      clock,
      seats: [{ type: 'human' }, { type: 'ai', aiDifficulty: 3 }],
    });

    const next = new ClientSandboxEngine({
      config: { boardType: board, numPlayers: 2, playerKinds: ['human', 'ai'] },
      interactionHandler: handler as never,
    });
    next.initFromSerializedState(
      kept.state,
      kept.seats.map((seat) => seat.type),
      handler as never,
      kept.seats.map((seat) => seat.aiDifficulty ?? 4),
      undefined,
      kept.opening,
      true
    );
    const back = next.getGameState();
    expect(back.id).toBe(state.id);
    expect(back.moveHistory).toHaveLength(state.moveHistory.length);
    expect([...back.board.stacks.keys()]).toEqual([...state.board.stacks.keys()]);
    expect(back.currentPhase).toBe(state.currentPhase);
    expect(back.rulesOptions).toEqual(state.rulesOptions);
    expect(next.getUndoIndex()).toBe(engine.getUndoIndex());
  });

  it.each([0, 500])(
    'keeps the playable step and current times during a decision (after %i ms)',
    async (delay) => {
      const { engine, opening, state } = await startedGame();
      restoreRecording(engine, opening, null);
      const clock = { initialTimeMs: 900_000, incrementMs: 0, times: { 1: 890_000, 2: 900_000 } };
      const options = {
        engine,
        version: 1,
        autoSaveGames: true,
        account: null,
        choosing: false,
        position: state,
        readClock: () => clock,
        check: jest.fn(),
        setConfig: jest.fn(),
        createHandler: jest.fn(),
        createEngine: jest.fn(),
        onOpen: jest.fn(),
      };
      jest.useFakeTimers();
      const hook = renderHook((props) => useUnfinishedGame(props), { initialProps: options });
      try {
        // A prompt can arrive before the preceding placement reaches storage.
        act(() => {
          jest.advanceTimersByTime(delay);
        });
        const asking = { ...state, currentPhase: 'line_processing' as const };
        const now = { ...clock, times: { 1: 872_000, 2: 900_000 } };
        jest.spyOn(engine, 'getGameState').mockReturnValue(asking);
        hook.rerender({ ...options, position: asking, choosing: true, readClock: () => now });
        act(() => {
          window.dispatchEvent(new Event('pagehide'));
        });
        const saved = readUnfinishedGame(null);
        expect(saved?.state.currentPhase).toBe('movement');
        expect(saved?.state.moveHistory).toHaveLength(state.moveHistory.length);
        expect(saved?.clock).toEqual(now);
      } finally {
        hook.unmount();
        jest.useRealTimers();
      }
    }
  );

  async function recordingStep(board: BoardType = 'square8') {
    const { engine, opening, state } = await startedGame(board);
    restoreRecording(engine, opening, null);
    const settled = {
      engine,
      version: 1,
      autoSaveGames: true,
      account: null,
      choosing: false,
      position: state,
      readClock: undefined,
      check: jest.fn(),
      setConfig: jest.fn(),
      createHandler: jest.fn(),
      createEngine: jest.fn(),
      onOpen: jest.fn(),
    };
    return { engine, opening, state, settled };
  }

  it('warns only during a failed save and clears the warning when writing works again', async () => {
    const { state, settled } = await recordingStep();
    const hook = renderHook((props) => useUnfinishedGame(props), { initialProps: settled });
    const leave = () =>
      act(() => {
        window.dispatchEvent(new Event('pagehide'));
      });
    const full = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });
    try {
      leave();
      expect(readUnfinishedGame(null)).toBeNull();
      expect(hook.result.current.saveFailed).toBe(true);
      hook.rerender({ ...settled, autoSaveGames: false });
      expect(hook.result.current.saveFailed).toBe(false);
      hook.rerender(settled);
      leave();
      expect(hook.result.current.saveFailed).toBe(true);
    } finally {
      full.mockRestore();
    }
    leave();
    expect(readUnfinishedGame(null)?.gameId).toBe(state.id);
    expect(hook.result.current.saveFailed).toBe(false);
    hook.unmount();
  });

  it.each(['first save', 'clock update'])(
    'keeps a %s warning while another game prevents a retry',
    async (when) => {
      const { state, settled } = await recordingStep();
      const other = await startedGame('hex8');
      const hook = renderHook(() => useUnfinishedGame(settled));
      const leave = () =>
        act(() => {
          window.dispatchEvent(new Event('pagehide'));
        });
      if (when === 'clock update') leave();
      const full = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
        throw new DOMException('full', 'QuotaExceededError');
      });
      try {
        leave();
      } finally {
        full.mockRestore();
      }
      expect(hook.result.current.saveFailed).toBe(true);
      expect(readUnfinishedGame(null)).toBeNull();
      keepUnfinishedGame(other.state, other.opening, { board: other.engine, accountId: null });
      leave();
      expect(readUnfinishedGame(null)?.gameId).toBe(other.state.id);
      expect(hook.result.current.saveFailed).toBe(true);
      dropUnfinishedGame(other.state.id);
      leave();
      expect(readUnfinishedGame(null)?.gameId).toBe(state.id);
      expect(hook.result.current.saveFailed).toBe(false);
      hook.unmount();
    }
  );

  it.each(['none', 'before', 'during'])(
    'resumes saving without a move (other tab wrote: %s)',
    async (otherTab) => {
      const { opening, state, settled } = await recordingStep();
      jest.useFakeTimers();
      const hook = renderHook((props) => useUnfinishedGame(props), { initialProps: settled });
      try {
        act(() => {
          jest.advanceTimersByTime(500);
        });
        expect(readUnfinishedGame(null)?.gameId).toBe(state.id);
        const writeOtherGame = () =>
          keepUnfinishedGame(
            { ...state, id: 'another' },
            { ...opening, id: 'another' },
            { board: {}, accountId: null }
          );
        if (otherTab === 'before') writeOtherGame();
        hook.rerender({ ...settled, autoSaveGames: false });
        const expected = otherTab === 'before' ? 'another' : undefined;
        expect(readUnfinishedGame(null)?.gameId).toBe(expected);
        act(() => {
          window.dispatchEvent(new Event('pagehide'));
        });
        expect(readUnfinishedGame(null)?.gameId).toBe(expected);
        if (otherTab === 'during') writeOtherGame();
        hook.rerender(settled);
        act(() => {
          jest.advanceTimersByTime(500);
        });
        expect(readUnfinishedGame(null)?.gameId).toBe(otherTab === 'none' ? state.id : 'another');
        expect(hook.result.current.saveFailed).toBe(false);
      } finally {
        hook.unmount();
        jest.useRealTimers();
      }
    }
  );

  it.each(['square8', 'hex8'] as const)(
    'keeps the running clock with the last playable step on return from Help on %s',
    async (board) => {
      const { engine, state, settled } = await recordingStep(board);
      const clock = (ms: number) => ({
        initialTimeMs: 60_000,
        incrementMs: 0,
        times: { 1: ms, 2: 60_000 },
      });
      const before = { ...settled, readClock: () => clock(55_000) };
      const first = renderHook((props) => useUnfinishedGame(props), { initialProps: before });
      const halfway = { ...state, currentPhase: 'line_processing' as const };
      jest.spyOn(engine, 'getGameState').mockReturnValue(halfway);
      const asking = {
        ...before,
        choosing: true,
        position: halfway,
        readClock: () => clock(50_000),
      };
      first.rerender(asking);
      first.unmount();
      expect(readUnfinishedGame(null)?.clock).toEqual(asking.readClock());

      // The engine and question survive the trip to Help. Time runs again on return.
      const back = renderHook((props) => useUnfinishedGame(props), { initialProps: asking });
      back.rerender({ ...asking, readClock: () => clock(35_000) });
      act(() => {
        window.dispatchEvent(new Event('pagehide'));
      });
      const saved = readUnfinishedGame(null);
      expect(saved?.state.currentPhase).toBe('movement');
      expect(saved?.state.moveHistory).toHaveLength(state.moveHistory.length);
      expect(saved?.clock).toEqual(clock(35_000));

      // A newer save from another tab still wins over a clock update.
      const other = await startedGame(board);
      keepUnfinishedGame(other.state, other.opening, { board: other.engine, accountId: null });
      back.unmount();
      expect(readUnfinishedGame(null)?.gameId).toBe(other.state.id);
    }
  );

  it('keeps the step before a turn that asks twice', async () => {
    const { engine, state, settled } = await recordingStep();
    const hook = renderHook((props) => useUnfinishedGame(props), { initialProps: settled });
    // The page also draws between the two questions, in the middle of the turn.
    const halfway = { ...state, currentPhase: 'line_processing' as const };
    jest.spyOn(engine, 'getGameState').mockReturnValue(halfway);
    hook.rerender({ ...settled, position: halfway, choosing: true });
    hook.rerender({ ...settled, position: halfway });
    hook.rerender({ ...settled, position: { ...halfway }, choosing: true });
    act(() => {
      window.dispatchEvent(new Event('pagehide'));
    });
    expect(readUnfinishedGame(null)?.state.currentPhase).toBe('movement');
    hook.unmount();
  });

  it('is only offered to the person who played it', async () => {
    const { opening, state } = await startedGame();
    keepUnfinishedGame(state, opening, { board: {}, accountId: 'a' });
    expect(readUnfinishedGame(null)).toBeNull();
    expect(readUnfinishedGame('b')).toBeNull();
    expect(readUnfinishedGame('a')?.gameId).toBe(state.id);
  });

  it('is not kept before a person has moved or after the end', async () => {
    const { opening, state } = await startedGame();
    expect(keepUnfinishedGame(opening, opening, { board: {}, accountId: null })).toBe(false);
    expect(
      keepUnfinishedGame({ ...state, gameStatus: 'completed' }, opening, {
        board: {},
        accountId: null,
      })
    ).toBe(false);
    expect(localStorage.getItem(KEY)).toBeNull();
  });

  it('forgets only the named game', async () => {
    const { opening, state } = await startedGame();
    keepUnfinishedGame(state, opening, { board: {}, accountId: null });
    dropUnfinishedGame('another game');
    expect(readUnfinishedGame(null)).not.toBeNull();
    dropUnfinishedGame(state.id);
    expect(localStorage.getItem(KEY)).toBeNull();
  });

  it('ignores damaged data and drops the old position when storage is full', async () => {
    const { opening, state } = await startedGame();
    keepUnfinishedGame(state, opening, { board: {}, accountId: null });
    const good = localStorage.getItem(KEY)!;
    for (const bad of ['{', 'null', '{"version":9}', good.replace('"active"', '"completed"')]) {
      localStorage.setItem(KEY, bad);
      expect(readUnfinishedGame(null)).toBeNull();
    }
    localStorage.setItem(KEY, good);
    const full = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });
    expect(keepUnfinishedGame(state, opening, { board: {}, accountId: null })).toBe(false);
    full.mockRestore();
    expect(localStorage.getItem(KEY)).toBeNull();
  });

  it.each([
    ['square8', false],
    ['hex8', false],
    ['square8', true],
  ] as const)(
    'can save the same turn when storage recovers on %s (other tab wrote: %s)',
    async (boardType, replaced) => {
      const { engine, opening, state } = await startedGame(boardType);
      const save = (ms: number) =>
        keepUnfinishedGame(state, opening, {
          board: engine,
          accountId: null,
          clock: { initialTimeMs: 60_000, incrementMs: 0, times: { 1: ms, 2: 60_000 } },
        });
      expect(save(50_000)).toBe(true);

      // Hiding the page and then leaving it can save the same step twice.
      const full = jest.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
        throw new DOMException('full', 'QuotaExceededError');
      });
      try {
        expect(save(45_000)).toBe(false);
        expect(readUnfinishedGame(null)).toBeNull();
      } finally {
        full.mockRestore();
      }

      if (replaced) {
        const next = await startedGame('hex8');
        keepUnfinishedGame(next.state, next.opening, { board: next.engine, accountId: null });
        expect(save(44_000)).toBe(false);
        expect(readUnfinishedGame(null)?.gameId).toBe(next.state.id);
      } else {
        expect(save(44_000)).toBe(true);
        expect(readUnfinishedGame(null)?.clock?.times[1]).toBe(44_000);
      }
    }
  );

  describe('with a second tab', () => {
    const entry = () => localStorage.getItem(KEY);

    it.each(['empty', 'newer game'])(
      'after a failed first write an idle tab only refills an empty slot (%s)',
      async (slot) => {
        const game = await startedGame();
        const other = await startedGame('hex8');
        const save = ({ engine, state, opening }: typeof game) =>
          keepUnfinishedGame(state, opening, { board: engine, accountId: null });

        const full = jest.spyOn(Storage.prototype, 'setItem').mockImplementationOnce(() => {
          throw new DOMException('full', 'QuotaExceededError');
        });
        try {
          expect(save(game)).toBe(false);
        } finally {
          full.mockRestore();
        }
        expect(entry()).toBeNull();
        if (slot === 'newer game') expect(save(other)).toBe(true);
        const newer = entry();

        // Closing the idle tab retries the same position, without a move.
        expect(save(game)).toBe(slot === 'empty');
        if (slot === 'newer game') expect(entry()).toBe(newer);
        else expect(readUnfinishedGame(null)?.gameId).toBe(game.state.id);
      }
    );

    it('leaves a played game available when a new board is closed before its first move', async () => {
      const kept = await startedGame();
      const next = await startedGame('hex8');
      keepUnfinishedGame(kept.state, kept.opening, { board: kept.engine, accountId: null });
      const previous = entry();
      expect(previous).not.toBeNull();
      expect(keepUnfinishedGame(next.opening, next.opening, { board: {}, accountId: null })).toBe(
        false
      );
      expect(entry()).toBe(previous);
    });

    it.each(['replacement', 'ended', 'clock', 'unchanged'] as const)(
      'checks the offered game again after checking opponents (%s)',
      async (change) => {
        const { engine, state, opening } = await startedGame();
        const other = await startedGame('hex8');
        const save = { board: engine, accountId: null };
        const clock = { initialTimeMs: 30000, incrementMs: 0, times: { 1: 29000, 2: 30000 } };
        keepUnfinishedGame(state, opening, { ...save, clock });
        const options = {
          engine: null,
          account: null,
          version: 0,
          autoSaveGames: true,
          choosing: false,
          position: null,
          readClock: undefined,
          check: jest.fn(async () => 'service' as const),
          setConfig: jest.fn(),
          createHandler: jest.fn(() => handler),
          createEngine: jest.fn(
            () =>
              new ClientSandboxEngine({
                config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'ai'] },
                interactionHandler: handler,
              })
          ),
          onOpen: jest.fn(),
        };
        const hook = renderHook(() => useUnfinishedGame(options));
        let latest: string | null = null;
        await act(async () => {
          hook.result.current.continueGame();
          expect(options.check).toHaveBeenCalledTimes(1);
          // Another tab writes while the check is pending. Its storage event can arrive later.
          if (change === 'replacement') {
            keepUnfinishedGame(other.state, other.opening, {
              board: other.engine,
              accountId: null,
            });
            window.dispatchEvent(new Event('storage'));
          }
          if (change === 'ended') dropUnfinishedGame(state.id);
          if (change === 'clock') {
            keepUnfinishedGame(state, opening, {
              ...save,
              clock: { ...clock, times: { 1: 18000, 2: 30000 } },
            });
          }
          latest = entry();
        });
        if (change === 'unchanged') {
          expect(options.onOpen).toHaveBeenCalledTimes(1);
          expect(readUnfinishedGame(null)?.clock).toEqual(clock);
        } else {
          expect(entry()).toBe(latest);
          expect(options.createEngine).not.toHaveBeenCalled();
          expect(options.setConfig).not.toHaveBeenCalled();
          expect(hook.result.current.game).toEqual(readUnfinishedGame(null));
        }
      }
    );

    it('an idle tab updates its own clock but never an entry of another tab', async () => {
      const { opening, state } = await startedGame();
      const clock = (ms: number) => ({ initialTimeMs: 9, incrementMs: 1, times: { 1: ms, 2: 9 } });
      const idle = { board: {}, accountId: null };
      keepUnfinishedGame(state, opening, { ...idle, clock: clock(8) });
      expect(keepUnfinishedGame(state, opening, { ...idle, clock: clock(5) })).toBe(true);
      expect(readUnfinishedGame(null)?.clock?.times[1]).toBe(5);

      // The other tab goes on with the same game.
      const other = { board: {}, accountId: null };
      keepUnfinishedGame({ ...state, currentPlayer: 2 }, opening, other);
      const newer = entry();
      expect(keepUnfinishedGame(state, opening, { ...idle, clock: clock(4) })).toBe(false);
      expect(entry()).toBe(newer);

      // It ends the game.
      dropUnfinishedGame(state.id);
      expect(keepUnfinishedGame(state, opening, idle)).toBe(false);
      expect(entry()).toBeNull();

      // A step in the first tab is worth keeping again.
      expect(keepUnfinishedGame({ ...state, currentPlayer: 2 }, opening, idle)).toBe(true);
    });
  });
});
