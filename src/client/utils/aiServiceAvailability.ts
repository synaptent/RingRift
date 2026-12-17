/**
 * Utility for detecting whether AI service endpoints are available.
 *
 * The sandbox AI endpoints (/api/games/sandbox/ai/move, etc.) are
 * served by the same Express backend, which proxies to the Python AI
 * service when AI_SERVICE_URL is configured server-side.
 *
 * This switch permits a service request. Only the per-opponent preflight
 * and move response can establish availability. An outage during ordinary
 * play requires consent before switching to a local opponent.
 */
export function isSandboxAIServiceAvailable(): boolean {
  return true;
}

/**
 * Cached result of the availability check.
 * Computed once on first call to avoid repeated DOM/window checks.
 */
let cachedAvailability: boolean | null = null;

/**
 * Get cached sandbox AI service availability.
 * Uses cached result after first check for performance.
 */
export function getSandboxAIServiceAvailable(): boolean {
  if (cachedAvailability === null) {
    cachedAvailability = isSandboxAIServiceAvailable();
  }
  return cachedAvailability;
}

/**
 * Reset the cached availability (for testing).
 */
export function resetSandboxAIServiceAvailabilityCache(): void {
  cachedAvailability = null;
}
