import { useCallback, useRef, useState } from 'react';

/** A display setting with a fixed key. Reading a fallback must never save it. */
export function useDisplayPreference(key: string, fallback: boolean) {
  const [value, setValue] = useState(() => {
    try {
      const saved = window.localStorage.getItem(key);
      return saved === null ? fallback : saved === 'true';
    } catch {
      return fallback;
    }
  });

  const current = useRef(value);
  const change = useCallback(
    (next: boolean) => {
      // <details open> can fire a toggle event on mount or after a controlled update.
      if (current.current === next) return;
      current.current = next;
      setValue(next);
      try {
        window.localStorage.setItem(key, String(next));
      } catch {
        // Keep the choice for this page even if storage is unavailable.
      }
    },
    [key]
  );
  const toggle = useCallback(() => change(!current.current), [change]);

  return { value, change, toggle };
}
