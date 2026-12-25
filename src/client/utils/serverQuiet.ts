import type { ConnectionStatus } from '../domain/GameAPI';
import { SOCKET_PING_INTERVAL_MS } from '../../shared/utils/socketTimings';

/**
 * Nothing need arrive between two of the server's own checks, however long
 * somebody thinks. Silence means trouble only once a check is clearly late.
 */
export const SERVER_QUIET_AFTER_MS = SOCKET_PING_INTERVAL_MS + 10_000;

/** The connection looks open, but the server's regular check is overdue. */
export function isServerQuiet(
  status: ConnectionStatus,
  lastHeartbeatAt: number | null,
  now = Date.now()
): boolean {
  return (
    status === 'connected' &&
    lastHeartbeatAt !== null &&
    Number.isFinite(lastHeartbeatAt) &&
    now - lastHeartbeatAt > SERVER_QUIET_AFTER_MS
  );
}
