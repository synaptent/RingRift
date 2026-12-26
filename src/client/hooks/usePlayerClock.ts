import { useEffect, useState } from 'react';

/**
 * A player's remaining time in milliseconds. It counts down here while the
 * clock runs and starts again from each new value the game supplies.
 */
export function usePlayerClock(timeRemaining: number, running: boolean): number {
  const [sample, setSample] = useState<{ base: number; remaining: number } | null>(null);

  useEffect(() => {
    setSample(null);
    if (!running || timeRemaining <= 0) return;
    const deadline = Date.now() + timeRemaining;
    const tick = () => {
      const remaining = Math.max(0, deadline - Date.now());
      setSample({ base: timeRemaining, remaining });
      if (remaining > 0) timer = setTimeout(tick, Math.min(200, remaining));
    };
    // Schedule the last tick at the deadline, even for a sub-200ms reading.
    let timer = setTimeout(tick, Math.min(200, timeRemaining));
    return () => clearTimeout(timer);
  }, [timeRemaining, running]);

  // Render a new reading immediately, before the effect replaces the old timer.
  return running && sample?.base === timeRemaining ? sample.remaining : Math.max(0, timeRemaining);
}
