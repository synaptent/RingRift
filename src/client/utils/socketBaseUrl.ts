import { configuredApiBase } from './apiBase';
import { getClientEnv } from './clientEnv';

/**
 * Derive the WebSocket base URL from environment configuration.
 *
 * This helper is shared between the legacy GameContext implementation
 * and the new SocketGameConnection service so that the URL selection
 * logic has a single source of truth.
 */
export function getSocketBaseUrl(): string {
  const env = getClientEnv();
  const wsUrl = env.VITE_WS_URL as string | undefined;
  if (wsUrl) {
    return wsUrl.replace(/\/$/, '');
  }

  const apiUrl = configuredApiBase();
  if (apiUrl !== undefined) {
    // A path in an io() URL selects a namespace. Our HTTP prefix is not one.
    return new URL(
      apiUrl,
      typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000'
    ).origin;
  }

  if (typeof window !== 'undefined' && window.location?.origin) {
    const origin = window.location.origin;
    if (origin === 'http://localhost:5173' || origin === 'https://localhost:5173') {
      return 'http://localhost:3000';
    }
    return origin;
  }

  return 'http://localhost:3000';
}
