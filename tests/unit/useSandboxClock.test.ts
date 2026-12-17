/**
 * @jest-environment jsdom
 *
 * The sandbox clock shows each player's stored time minus the time since
 * their turn started, adds the increment once when the turn passes, and
 * starts again on a new game.
 */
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
