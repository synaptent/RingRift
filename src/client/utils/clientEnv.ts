/** Read the build's allowlisted public settings. Keep the complete member
 * expression intact for Vite. Jest can supply this object without import.meta. */
export function getClientEnv(): Record<string, string | undefined> {
  return (
    (globalThis as typeof globalThis & { __VITE_ENV__?: Record<string, string | undefined> })
      .__VITE_ENV__ ?? {}
  );
}
