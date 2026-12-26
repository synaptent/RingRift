import { useLayoutEffect } from 'react';
import { act, render, renderHook, screen } from '@testing-library/react';
import { usePlayerClock } from '../../../src/client/hooks/usePlayerClock';
import { PlayerPanel } from '../../../src/client/components/game/PlayerPanel';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import { createTestGameState, createTestPlayer } from '../../utils/fixtures';

function table(timeRemaining: number, running = true, onPaint?: (text: string) => void) {
  const game = createTestGameState({
    currentPlayer: 1,
    gameStatus: 'active',
    players: [createTestPlayer(1, { type: 'human', timeRemaining }), createTestPlayer(2)],
  });
  const [player] = toHUDViewModel(game, {
    connectionStatus: 'connected',
    lastHeartbeatAt: null,
    isSpectator: false,
  }).players;
  return (
    <AccessibilityProvider>
      <PlayerPanel player={{ ...player, clockRunning: running }} ringGoal={18} territoryGoal={33} />
      {onPaint && <ReadClock record={onPaint} />}
    </AccessibilityProvider>
  );
}

function ReadClock({ record }: { record: (text: string) => void }) {
  useLayoutEffect(() => {
    record(screen.getByRole('timer').textContent ?? '');
  });
  return null;
}

describe('the last second on the player clock', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it.each([1, 250, 999])('distinguishes a paused %i ms from a flag', (ms) => {
    render(table(ms, false));
    act(() => {
      jest.advanceTimersByTime(2000);
    });
    expect(screen.getByRole('timer')).toHaveTextContent('<1s');
    expect(screen.getByRole('timer')).toHaveAccessibleName(/less than a second left/i);
  });

  it('reaches zero at expiry even between normal 200ms ticks', () => {
    render(table(1050));
    expect(screen.getByRole('timer')).toHaveTextContent('0:01');
    act(() => {
      jest.advanceTimersByTime(1049);
    });
    expect(screen.getByRole('timer')).toHaveTextContent('<1s');
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(screen.getByRole('timer')).toHaveTextContent('0:00');
    expect(screen.getByRole('timer')).toHaveAccessibleName(/0 minutes 0 seconds left/i);
  });

  it('does not leave a positive sample past a short deadline', () => {
    const { result } = renderHook(() => usePlayerClock(50, true));
    act(() => {
      jest.advanceTimersByTime(50);
    });
    expect(result.current).toBe(0);
  });

  it('shows replenished time on the first committed frame', () => {
    const view = render(table(0));
    const frames: string[] = [];
    view.rerender(table(30000, true, (text) => frames.push(text)));
    expect(frames[0]).toBe('0:30');
  });

  it('cancels an imminent flag on an updated reading', () => {
    const view = render(table(100));
    act(() => {
      jest.advanceTimersByTime(50);
    });
    view.rerender(table(900000));
    act(() => {
      jest.advanceTimersByTime(500);
    });
    expect(screen.getByRole('timer')).toHaveTextContent('14:59');
  });
});
