import { useEffect, useState } from 'react';

/**
 * A player's remaining time in milliseconds. It counts down here while the
 * clock runs and starts again from each new value the game supplies.
 */
export function usePlayerClock(timeRemaining: number, running: boolean): number {
  const [display, setDisplay] = useState(timeRemaining);

  useEffect(() => {
    setDisplay(timeRemaining);
    if (!running) return;
    const startedAt = Date.now();
    const timer = setInterval(
      () => setDisplay(Math.max(0, timeRemaining - (Date.now() - startedAt))),
      200
    );
    return () => clearInterval(timer);
  }, [timeRemaining, running]);

  return Math.max(0, display);
}
