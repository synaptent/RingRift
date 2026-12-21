/**
 * @jest-environment jsdom
 *
 * The sandbox clock shows each player's stored time minus the time since
 * their turn started, adds the increment once when the turn passes, and
 * starts again on a new game.
 */
import { useEffect } from 'react';
import { act, renderHook } from '@testing-library/react';
import { useSandboxClock } from '../../src/client/hooks/useSandboxClock';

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

  it('starts a retained untimed board without a first-frame timer or a later flag', () => {
    const active = state(1, 4);
    const enabled: boolean[] = [];
    const { result } = renderHook(() => {
      const clock = useSandboxClock(active, false);
      enabled.push(clock.clockEnabled);
      return clock;
    });
    expect(enabled[0]).toBe(false);
    act(() => jest.advanceTimersByTime(result.current.timeControl.initialTimeMs + 1000));
    expect(result.current.playerTimes).toEqual({});
    expect(result.current.flaggedPlayer).toBeNull();

    act(() => result.current.setClockEnabled(true));
    act(() => jest.advanceTimersByTime(1000));
    expect(result.current.playerTimes[1]).toBe(result.current.timeControl.initialTimeMs - 1000);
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
});
