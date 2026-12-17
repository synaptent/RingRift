import { useEffect, useMemo, useRef } from 'react';

export type LaunchStage = 'checking' | 'creating' | null;

/** One setup page owns one readiness check and game creation at a time. */
export function useGameLaunch(onStage?: (stage: LaunchStage) => void) {
  const pending = useRef<AbortController | null>(null);
  const mounted = useRef(true);
  const launch = useMemo(
    () => ({
      async run<T>(action: (signal: AbortSignal) => Promise<T>): Promise<T | null> {
        if (!mounted.current || pending.current) return null;
        const owner = new AbortController();
        pending.current = owner;
        onStage?.('checking');
        try {
          const result = await action(owner.signal);
          return owner.signal.aborted ? null : result;
        } finally {
          if (pending.current === owner) {
            pending.current = null;
            onStage?.(null);
          }
        }
      },
      submitting(signal: AbortSignal) {
        if (pending.current?.signal === signal) onStage?.('creating');
      },
      cancel() {
        const owner = pending.current;
        pending.current = null;
        owner?.abort();
        if (mounted.current && owner) onStage?.(null);
      },
    }),
    [onStage]
  );
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
      launch.cancel();
    };
  }, [launch]);
  return launch;
}
