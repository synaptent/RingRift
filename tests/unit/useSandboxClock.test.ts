/**
 * @jest-environment jsdom
 *
 * The sandbox clock shows each player's stored time minus the time since
 * their turn started, adds the increment once when the turn passes, and
 * starts again on a new game.
 */
import { StrictMode, useEffect } from 'react';
import { act, renderHook } from '@testing-library/react';
import { continueClock, useSandboxClock } from '../../src/client/hooks/useSandboxClock';

function state(currentPlayer: number, moves: number, id = 'sandbox-local'): any {
  return {
    id,
    gameStatus: 'active',
    currentPlayer,
    players: [{ playerNumber: 1 }, { playerNumber: 2 }],
    moveHistory: Array.from({ length: moves }, (_, i) => ({ player: (i % 2) + 1 })),
  };
}

describe('useSandboxClock', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => jest.useRealTimers());

  it('samples a clock between ticks at each save, including at the deadline', () => {
    const board = state(1, 1);
    const { result } = renderHook(() => useSandboxClock(board));
    const { initialTimeMs: full } = result.current.timeControl;
    const start = Date.now();
    const read = result.current.readClock;
    for (const elapsed of [731, 3534, full, full + 1]) {
      // No React update or timer callback before the phone saves the game.
      jest.setSystemTime(start + elapsed);
      expect(read?.()?.times).toEqual({ 1: Math.max(0, full - elapsed), 2: full });
      expect(result.current.playerTimes[1]).toBe(full);
    }
  });

  it('starts a retained untimed board without a first-frame timer or a later flag', () => {
    const active = state(1, 4);
    const enabled: boolean[] = [];
    const { result } = renderHook(() => {
      const clock = useSandboxClock(active, false);
      enabled.push(clock.clockEnabled);
      return clock;
    });
    expect(enabled[0]).toBe(false);
    expect(result.current.readClock).toBeUndefined();
    act(() => jest.advanceTimersByTime(result.current.timeControl.initialTimeMs + 1000));
    expect(result.current.playerTimes).toEqual({});
    expect(result.current.flaggedPlayer).toBeNull();

    act(() => result.current.setClockEnabled(true));
    act(() => jest.advanceTimersByTime(1000));
    expect(result.current.playerTimes[1]).toBe(result.current.timeControl.initialTimeMs - 1000);
  });

  it('goes back with a taken-back game, also after a loss on time', () => {
    const boards = [{}, {}, {}];
    const { result, rerender } = renderHook(({ board, key }) => useSandboxClock(board, true, key), {
      initialProps: { board: state(1, 0), key: boards[0] },
      wrapper: StrictMode,
    });
    const { initialTimeMs, incrementMs } = result.current.timeControl;
    act(() => jest.advanceTimersByTime(60_000));
    rerender({ board: state(2, 1), key: boards[0] });
    const afterFirst = initialTimeMs - 60_000 + incrementMs;
    act(() => jest.advanceTimersByTime(30_000));
    rerender({ board: state(1, 2), key: boards[0] });
    expect(result.current.playerTimes).toEqual({
      1: afterFirst,
      2: initialTimeMs - 30_000 + incrementMs,
    });

    // Player 1 runs out of time. The clock must not flag the resumed board at once.
    act(() => jest.advanceTimersByTime(initialTimeMs + 1000));
    expect(result.current.flaggedPlayer).toBe(1);
    rerender({ board: { ...state(1, 2), gameStatus: 'completed' }, key: boards[0] });
    continueClock(boards[0], boards[1]);
    rerender({ board: state(2, 1, 'resumed'), key: boards[1] });
    expect(result.current.flaggedPlayer).toBeNull();
    expect(result.current.playerTimes).toEqual({ 1: afterFirst, 2: initialTimeMs });
    act(() => jest.advanceTimersByTime(2000));
    expect(result.current.playerTimes).toEqual({ 1: afterFirst, 2: initialTimeMs - 2000 });

    // A second step back returns to the full clocks, and no increment is paid for it.
    continueClock(boards[1], boards[2]);
    rerender({ board: state(1, 0, 'resumed'), key: boards[2] });
    expect(result.current.playerTimes).toEqual({ 1: initialTimeMs, 2: initialTimeMs });
  });

  describe('retained local clock', () => {
    const mount = (engine: object, s = state(1, 4), enabled = true) => {
      const first: number[] = [];
      const hook = renderHook(
        ({ board, key }) => {
          const clock = useSandboxClock(board, enabled, key);
          useEffect(() => {
            first.push(clock.playerTimes[board.currentPlayer]);
          });
          return clock;
        },
        { initialProps: { board: s, key: engine }, wrapper: StrictMode }
      );
      return { ...hook, first };
    };

    it('keeps both balances, including partial seconds, and increments only on a real pass', () => {
      const engine = {};
      const first = mount(engine);
      const { initialTimeMs: full, incrementMs } = first.result.current.timeControl;
      act(() => jest.advanceTimersByTime(17500));
      first.rerender({ board: state(2, 5), key: engine });
      act(() => jest.advanceTimersByTime(4321));
      first.unmount();
      act(() => jest.advanceTimersByTime(full + 1000));
      const second = mount(engine, state(2, 5));
      expect(second.first[0]).toBe(full - 4321);
      expect(second.result.current.flaggedPlayer).toBeNull();
      expect(second.result.current.playerTimes).toEqual({
        1: full - 17500 + incrementMs,
        2: full - 4321,
      });
      act(() => jest.advanceTimersByTime(1213));
      second.unmount();
      const third = mount(engine, state(1, 6));
      expect(third.result.current.playerTimes).toEqual({
        1: full - 17500 + incrementMs,
        2: full - 5534 + incrementMs,
      });
      act(() => jest.advanceTimersByTime(1000));
      expect(third.result.current.playerTimes[1]).toBe(full - 18500 + incrementMs);
    });

    it('does not forfeit again on Undo after returning to a timed-out board', () => {
      const engine = {};
      const game = (player: number, moves: number) => {
        const board = state(player, moves);
        board.players[1].type = 'ai';
        return board;
      };
      const first = mount(engine, game(1, 0));
      const { initialTimeMs: full } = first.result.current.timeControl;
      jest.setSystemTime(Date.now() + 31_000);
      first.rerender({ board: game(2, 1), key: engine });
      first.rerender({ board: game(1, 2), key: engine });
      jest.setSystemTime(Date.now() + full);
      const ended = { ...game(1, 2), gameStatus: 'completed' };
      first.rerender({ board: ended, key: engine });
      first.unmount();

      const returned = mount(engine, ended);
      expect(returned.result.current.playerTimes[1]).toBe(0);
      const earlier = {};
      continueClock(engine, earlier);
      returned.first.length = 0;
      returned.rerender({ board: { ...game(1, 0), id: 'resumed' }, key: earlier });
      expect(returned.first[0]).toBe(full);
      expect(returned.result.current.flaggedPlayer).toBeNull();
      act(() => jest.advanceTimersByTime(1000));
      expect(returned.result.current.playerTimes[1]).toBe(full - 1000);
    });

    it('restores both earlier balances across navigation and consecutive takebacks', () => {
      const engine = {};
      const first = mount(engine, state(1, 0));
      const { initialTimeMs: full, incrementMs } = first.result.current.timeControl;
      jest.setSystemTime(Date.now() + 43_125);
      first.rerender({ board: state(2, 1), key: engine });
      jest.setSystemTime(Date.now() + 26_750);
      first.rerender({ board: state(1, 2), key: engine });
      jest.setSystemTime(Date.now() + 4_500);
      first.unmount();

      const returned = mount(engine, state(1, 2));
      const earlier = {};
      continueClock(engine, earlier);
      returned.rerender({ board: state(2, 1), key: earlier });
      expect(returned.result.current.playerTimes).toEqual({
        1: full - 43_125 + incrementMs,
        2: full,
      });
      returned.unmount();

      const again = mount(earlier, state(2, 1));
      const start = {};
      continueClock(earlier, start);
      again.rerender({ board: state(1, 0), key: start });
      expect(again.result.current.playerTimes).toEqual({ 1: full, 2: full });
    });

    it('resumes a partial turn without overwriting its starting balance for Undo', () => {
      const engine = {};
      const first = mount(engine, state(1, 0));
      const full = first.result.current.timeControl.initialTimeMs;
      jest.setSystemTime(Date.now() + 30_125);
      first.unmount();

      const returned = mount(engine, state(1, 0));
      expect(returned.result.current.playerTimes[1]).toBe(full - 30_125);
      jest.setSystemTime(Date.now() + 20_000);
      returned.rerender({ board: state(2, 1), key: engine });
      const earlier = {};
      continueClock(engine, earlier);
      returned.rerender({ board: state(1, 0), key: earlier });
      expect(returned.result.current.playerTimes).toEqual({ 1: full, 2: full });
    });

    // A saved game does not hold the clocks, so it reopens on full ones. Undo can go
    // back past that point, where no earlier times were ever recorded.
    it.each([
      ['a loss on time', true],
      ['an ordinary turn', false],
    ])('gives back the times a saved game reopened with after %s', (_name, lost) => {
      const engine = {};
      const game = (player: number, moves: number) => {
        const board = state(player, moves);
        board.players[1].type = 'ai';
        return board;
      };
      const opened = mount(engine, game(1, 4));
      const full = opened.result.current.timeControl.initialTimeMs;
      if (lost) {
        act(() => jest.advanceTimersByTime(full + 1000));
        expect(opened.result.current.flaggedPlayer).toBe(1);
        opened.rerender({ board: { ...game(1, 4), gameStatus: 'completed' }, key: engine });
      } else {
        act(() => jest.advanceTimersByTime(60_000));
        opened.rerender({ board: game(2, 5), key: engine });
        expect(opened.result.current.playerTimes[1]).toBeLessThan(full);
      }

      const earlier = {};
      continueClock(engine, earlier);
      opened.rerender({ board: { ...game(1, 2), id: 'resumed' }, key: earlier });
      expect(opened.result.current.playerTimes).toEqual({ 1: full, 2: full });
      act(() => jest.advanceTimersByTime(1000));
      expect(opened.result.current.flaggedPlayer).toBeNull();
      expect(opened.result.current.playerTimes).toEqual({ 1: full - 1000, 2: full });

      // So does a second Undo, further back still.
      const start = {};
      continueClock(earlier, start);
      opened.rerender({ board: { ...game(1, 0), id: 'resumed' }, key: start });
      expect(opened.result.current.playerTimes).toEqual({ 1: full, 2: full });
      act(() => jest.advanceTimersByTime(1000));
      expect(opened.result.current.playerTimes).toEqual({ 1: full - 1000, 2: full });
    });

    it('keeps zero on return even when leaving between ticks', () => {
      const engine = {};
      const first = mount(engine);
      jest.setSystemTime(Date.now() + first.result.current.timeControl.initialTimeMs);
      first.unmount();
      const restored = mount(engine);
      expect(restored.first[0]).toBe(0);
      expect(restored.result.current.flaggedPlayer).toBe(1);
    });

    it('keeps an ended board frozen without new flags or increments', () => {
      const engine = {};
      const first = mount(engine);
      const end = { ...state(2, 5), gameStatus: 'completed' };
      act(() => jest.advanceTimersByTime(2436));
      first.rerender({ board: end, key: engine });
      const recorded = first.result.current.playerTimes;
      first.unmount();
      act(() => jest.advanceTimersByTime(2000000));
      const restored = mount(engine, end);
      act(() => jest.advanceTimersByTime(4000));
      expect(restored.result.current.playerTimes).toEqual(recorded);
      expect(restored.result.current.flaggedPlayer).toBeNull();
    });

    it('exempts the AI even when its turn passes while away', () => {
      const engine = {};
      const board = state(1, 4);
      board.players[1].type = 'ai';
      const first = mount(engine, board);
      const { initialTimeMs: full, incrementMs } = first.result.current.timeControl;
      act(() => jest.advanceTimersByTime(15234));
      first.rerender({ board: { ...board, currentPlayer: 2 }, key: engine });
      jest.setSystemTime(Date.now() + full);
      first.unmount();
      jest.setSystemTime(Date.now() + full);
      const restored = mount(engine, { ...board, moveHistory: state(1, 6).moveHistory });
      expect(restored.first[0]).toBe(full - 15234 + incrementMs);
      expect(restored.result.current.playerTimes[2]).toBe(full);
      expect(restored.result.current.flaggedPlayer).toBeNull();
    });

    it.each(['another engine', 'other ID', 'rewind', 'disabled', 'same-page replacement'])(
      'does not attach a stale flag to %s',
      (kind) => {
        const key = {};
        const first = mount(key);
        const full = first.result.current.timeControl.initialTimeMs;
        jest.setSystemTime(Date.now() + full);
        if (kind === 'same-page replacement') {
          first.rerender({ board: state(1, 4), key: {} });
          expect(first.result.current.playerTimes[1]).toBe(full);
          expect(first.result.current.flaggedPlayer).toBeNull();
          return;
        }
        first.unmount();
        const next = mount(
          kind === 'another engine' ? {} : key,
          kind === 'rewind'
            ? state(1, 0)
            : kind === 'other ID'
              ? state(1, 4, 'other')
              : state(1, 4),
          kind !== 'disabled'
        );
        if (kind === 'disabled') {
          expect(next.result.current.playerTimes).toEqual({});
          act(() => next.result.current.setClockEnabled(true));
        }
        expect(next.result.current.playerTimes[1]).toBe(full);
        expect(next.result.current.flaggedPlayer).toBeNull();
      }
    );
  });

  it('counts down the mover, adds the increment once per turn, and resets on a new game', () => {
    const { result, rerender } = renderHook(({ s }) => useSandboxClock(s), {
      initialProps: { s: state(1, 0) },
    });
    const { initialTimeMs, incrementMs } = result.current.timeControl;

    act(() => jest.advanceTimersByTime(5_000));
    rerender({ s: state(1, 1) }); // P1 placed; still P1's turn
    expect(result.current.playerTimes[1]).toBe(initialTimeMs - 5_000);

    act(() => jest.advanceTimersByTime(5_000));
    rerender({ s: state(2, 2) }); // turn passes to P2
    expect(result.current.playerTimes[1]).toBe(initialTimeMs - 10_000 + incrementMs);
    expect(result.current.playerTimes[2]).toBe(initialTimeMs);

    act(() => jest.advanceTimersByTime(3_000));
    rerender({ s: state(2, 3) });
    expect(result.current.playerTimes[2]).toBe(initialTimeMs - 3_000);

    act(() => jest.advanceTimersByTime(2_000));
    rerender({ s: state(1, 4) }); // back to P1: display must not jump
    expect(result.current.playerTimes[1]).toBe(initialTimeMs - 10_000 + incrementMs);
    act(() => jest.advanceTimersByTime(1_000));
    rerender({ s: state(1, 5) });
    expect(result.current.playerTimes[1]).toBe(initialTimeMs - 11_000 + incrementMs);

    rerender({ s: state(1, 0) }); // new game
    rerender({ s: state(1, 0) });
    expect(result.current.playerTimes[1]).toBe(initialTimeMs);
    expect(result.current.playerTimes[2]).toBe(initialTimeMs);
  });

  it.each([
    ['new game', state(1, 4, 'next')],
    ['rewound history', state(1, 0)],
  ] as const)('never forfeits a replacement board on the previous clock (%s)', (_, next) => {
    const forfeit = jest.fn();
    const times: number[] = [];
    const { result, rerender } = renderHook(
      ({ s }) => {
        const clock = useSandboxClock(s);
        // The host can act on a flag from the very first committed render.
        useEffect(() => {
          if (clock.flaggedPlayer !== null) forfeit(clock.flaggedPlayer);
        }, [s, clock.flaggedPlayer]);
        useEffect(() => {
          if (s === next) times.push(clock.playerTimes[1]);
        });
        return clock;
      },
      { initialProps: { s: state(1, 4) } }
    );

    const { initialTimeMs } = result.current.timeControl;
    // Replace the position at expiry before the old board's next display tick.
    jest.setSystemTime(Date.now() + initialTimeMs);
    rerender({ s: next });
    expect(forfeit).not.toHaveBeenCalled();
    expect(times[0]).toBe(initialTimeMs);

    act(() => jest.advanceTimersByTime(1000));
    expect(result.current.playerTimes[1]).toBe(initialTimeMs - 1000);
    act(() => jest.advanceTimersByTime(initialTimeMs - 1000));
    expect(forfeit.mock.calls).toEqual([[1]]);
  });

  it('never flags, charges or grants an increment to an AI seat', () => {
    const aiTurn = state(2, 1);
    aiTurn.players[1].type = 'ai';
    const { result, rerender } = renderHook(({ s }) => useSandboxClock(s), {
      initialProps: { s: aiTurn },
    });
    const { initialTimeMs } = result.current.timeControl;
    act(() => jest.advanceTimersByTime(initialTimeMs + 1000));
    expect(result.current.playerTimes[2]).toBe(initialTimeMs);
    expect(result.current.flaggedPlayer).toBeNull();
    rerender({ s: { ...aiTurn, currentPlayer: 1 } });
    expect(result.current.playerTimes[2]).toBe(initialTimeMs);
    act(() => jest.advanceTimersByTime(1000));
    expect(result.current.playerTimes[1]).toBe(initialTimeMs - 1000);
  });

  describe("while the computer's move is still being shown", () => {
    const vsComputer = (currentPlayer: number, moves: number) => {
      const s = state(currentPlayer, moves);
      s.players[1].type = 'ai';
      return s;
    };
    const mount = (engine: object = {}) => {
      const hook = renderHook(({ s, showing }) => useSandboxClock(s, true, engine, showing), {
        initialProps: { s: vsComputer(2, 1), showing: false },
        wrapper: StrictMode,
      });
      return { ...hook, ...hook.result.current.timeControl, times: () => hook.result.current };
    };

    it('saves neither thinking nor playback time against the player', () => {
      const { rerender, times, initialTimeMs: full } = mount();
      jest.setSystemTime(Date.now() + 4321);
      expect(times().readClock?.()?.times).toEqual({ 1: full, 2: full });
      rerender({ s: vsComputer(1, 2), showing: true });
      jest.setSystemTime(Date.now() + 3456);
      expect(times().readClock?.()?.times).toEqual({ 1: full, 2: full });
      rerender({ s: vsComputer(1, 2), showing: false });
      jest.setSystemTime(Date.now() + 654);
      expect(times().readClock?.()?.times).toEqual({ 1: full - 654, 2: full });
    });

    it('starts the next turn when the move has been shown, and charges it once', () => {
      const { rerender, times, initialTimeMs, incrementMs } = mount();
      rerender({ s: vsComputer(1, 2), showing: true });
      act(() => jest.advanceTimersByTime(4000));
      expect(times().playerTimes[1]).toBe(initialTimeMs);

      rerender({ s: vsComputer(1, 2), showing: false });
      act(() => jest.advanceTimersByTime(3000));
      expect(times().playerTimes[1]).toBe(initialTimeMs - 3000);

      // A later slide in the same turn, or a new state object, gives no time back.
      rerender({ s: vsComputer(1, 2), showing: true });
      act(() => jest.advanceTimersByTime(1000));
      expect(times().playerTimes[1]).toBe(initialTimeMs - 4000);
      rerender({ s: vsComputer(2, 3), showing: false });
      expect(times().playerTimes).toEqual({
        1: initialTimeMs - 4000 + incrementMs,
        2: initialTimeMs,
      });
    });

    it.each([4000, 4137])('counts from the end of a %i ms computer move', (duration) => {
      const { rerender, times, initialTimeMs } = mount();
      const humanTurn = vsComputer(1, 2);
      rerender({ s: humanTurn, showing: true });
      act(() => jest.advanceTimersByTime(duration));
      rerender({ s: humanTurn, showing: false });
      act(() => jest.advanceTimersByTime(initialTimeMs - 1000));
      expect(times().flaggedPlayer).toBeNull();
      act(() => jest.advanceTimersByTime(1000));
      expect(times().flaggedPlayer).toBe(1);
    });

    it('costs nothing when the player leaves the page or the game ends meanwhile', () => {
      const engine = {};
      const { rerender, unmount, initialTimeMs } = mount(engine);
      rerender({ s: vsComputer(1, 2), showing: true });
      act(() => jest.advanceTimersByTime(2000));
      unmount();
      jest.advanceTimersByTime(60_000);

      const back = renderHook(({ s }) => useSandboxClock(s, true, engine), {
        initialProps: { s: vsComputer(1, 2) },
      });
      expect(back.result.current.playerTimes[1]).toBe(initialTimeMs);
      act(() => jest.advanceTimersByTime(1000));
      expect(back.result.current.playerTimes[1]).toBe(initialTimeMs - 1000);

      const other = mount();
      other.rerender({ s: vsComputer(1, 2), showing: true });
      act(() => jest.advanceTimersByTime(2000));
      const over = { ...vsComputer(1, 2), gameStatus: 'completed' };
      other.rerender({ s: over, showing: true });
      other.rerender({ s: over, showing: false });
      act(() => jest.advanceTimersByTime(5000));
      expect(other.times().playerTimes[1]).toBe(initialTimeMs);
      expect(other.times().flaggedPlayer).toBeNull();
    });
  });

  describe('terminal clock', () => {
    it('keeps zero on the first completed render and on later renders without flagging twice', () => {
      const readings: number[] = [];
      const { result, rerender } = renderHook(
        ({ s }) => {
          const clock = useSandboxClock(s);
          useEffect(() => {
            if (s.gameStatus === 'completed') readings.push(clock.playerTimes[1]);
          });
          return clock;
        },
        { initialProps: { s: state(1, 4) } }
      );
      const { initialTimeMs } = result.current.timeControl;
      act(() => jest.advanceTimersByTime(initialTimeMs));
      expect(result.current.flaggedPlayer).toBe(1);
      const end = { ...state(1, 4), gameStatus: 'completed' };
      rerender({ s: end });
      expect(result.current.flaggedPlayer).toBeNull();
      act(() => jest.advanceTimersByTime(2000));
      rerender({ s: { ...end } });
      expect(readings[0]).toBe(0);
      expect(result.current.playerTimes[1]).toBe(0);
      rerender({ s: state(1, 0) });
      expect(result.current.playerTimes[1]).toBe(initialTimeMs);
    });

    it.each(['completed', 'finished', 'abandoned'])(
      'freezes the actual mover without an increment on %s',
      (gameStatus) => {
        const { result, rerender } = renderHook(({ s }) => useSandboxClock(s), {
          initialProps: { s: state(1, 0) },
        });
        const { initialTimeMs } = result.current.timeControl;
        act(() => jest.advanceTimersByTime(3123));
        const end = { ...state(2, 1), gameStatus };
        rerender({ s: end });
        expect(result.current.playerTimes).toEqual({ 1: initialTimeMs - 3123, 2: initialTimeMs });
        act(() => jest.advanceTimersByTime(60_000));
        rerender({ s: { ...end } });
        expect(result.current.playerTimes).toEqual({ 1: initialTimeMs - 3123, 2: initialTimeMs });
        rerender({ s: state(1, 1, 'next') });
        expect(result.current.playerTimes[1]).toBe(initialTimeMs);
      }
    );

    it('never charges a final AI turn', () => {
      const aiTurn = state(2, 1);
      aiTurn.players[1].type = 'ai';
      const { result, rerender } = renderHook(({ s }) => useSandboxClock(s), {
        initialProps: { s: aiTurn },
      });
      const { initialTimeMs } = result.current.timeControl;
      act(() => jest.advanceTimersByTime(5000));
      const end = { ...aiTurn, currentPlayer: 1, gameStatus: 'completed' };
      rerender({ s: end });
      expect(result.current.playerTimes[2]).toBe(initialTimeMs);
      act(() => jest.advanceTimersByTime(5000));
      rerender({ s: { ...end } });
      expect(result.current.playerTimes[1]).toBe(initialTimeMs);
    });
  });

  it('flags the current player on the last millisecond of an incremented turn', () => {
    const { result, rerender } = renderHook(({ s }) => useSandboxClock(s), {
      initialProps: { s: state(1, 0) },
    });
    const { initialTimeMs, incrementMs } = result.current.timeControl;
    act(() => jest.advanceTimersByTime(15_127));
    rerender({ s: state(2, 1) });
    act(() => jest.advanceTimersByTime(236));
    rerender({ s: state(1, 2) });
    const left = initialTimeMs - 15_127 + incrementMs;
    expect(result.current.playerTimes[1]).toBe(left);
    act(() => jest.advanceTimersByTime(left - 1));
    expect(result.current.flaggedPlayer).toBeNull();
    act(() => jest.advanceTimersByTime(1));
    expect(result.current.flaggedPlayer).toBe(1);
    expect(result.current.playerTimes[1]).toBe(0);
  });

  it('flags a resumed clock with less than a second remaining at its deadline', () => {
    const engine = {};
    const turn = state(2, 3);
    const mount = () => renderHook(() => useSandboxClock(turn, true, engine));
    const first = mount();
    jest.setSystemTime(Date.now() + first.result.current.timeControl.initialTimeMs - 137);
    first.unmount();
    jest.setSystemTime(Date.now() + 60_000);
    const { result } = mount();
    expect(result.current.playerTimes[2]).toBe(137);
    act(() => jest.advanceTimersByTime(136));
    expect(result.current.flaggedPlayer).toBeNull();
    act(() => jest.advanceTimersByTime(1));
    expect(result.current.flaggedPlayer).toBe(2);
    expect(result.current.playerTimes[2]).toBe(0);
  });

  it('reports the player to move once their clock reaches zero', () => {
    const { result, rerender } = renderHook(({ s }) => useSandboxClock(s), {
      initialProps: { s: state(1, 0) },
    });
    const { initialTimeMs } = result.current.timeControl;
    expect(result.current.flaggedPlayer).toBeNull();

    act(() => jest.advanceTimersByTime(initialTimeMs - 1_000));
    rerender({ s: state(1, 0) });
    expect(result.current.flaggedPlayer).toBeNull();

    act(() => jest.advanceTimersByTime(2_000));
    expect(result.current.playerTimes[1]).toBe(0);
    expect(result.current.flaggedPlayer).toBe(1);

    rerender({ s: { ...state(1, 0), gameStatus: 'completed' } });
    expect(result.current.flaggedPlayer).toBeNull();
  });

  it('stops a clock at zero without an increment when the others play on', () => {
    const { result, rerender } = renderHook(({ s }) => useSandboxClock(s), {
      initialProps: { s: state(1, 4) },
    });
    const { initialTimeMs } = result.current.timeControl;
    act(() => jest.advanceTimersByTime(initialTimeMs + 500));
    expect(result.current.flaggedPlayer).toBe(1);
    const after = state(2, 5);
    after.moveHistory[4] = { player: 1, type: 'timeout' };
    rerender({ s: after });
    expect(result.current.playerTimes[1]).toBe(0);
    expect(result.current.flaggedPlayer).toBeNull();
    act(() => jest.advanceTimersByTime(1000));
    expect(result.current.playerTimes[2]).toBe(initialTimeMs - 1000);
  });
});
