import type { AuthenticatedSocket } from './server';

/**
 * The adapter can report membership before a join commits or after its
 * cancellation. A retry must subscribe after the old attempt has cleaned up.
 * Order only this socket and room, never the move lock or any chat/AI work.
 */
export async function subscribeToRoom(
  socket: AuthenticatedSocket,
  gameId: string,
  current: () => boolean
) {
  const pending = (socket.provisionalRooms ??= new Map<string, Promise<void>>());
  const previous = pending.get(gameId);
  let release!: () => void;
  const done = new Promise<void>((resolve) => {
    release = resolve;
  });
  pending.set(gameId, done);
  const finish = () => {
    if (pending.get(gameId) === done) pending.delete(gameId);
    release();
  };

  if (previous) await previous;
  if (!current() || socket.disconnected) {
    finish();
    return;
  }
  try {
    await socket.join(gameId);
  } catch (error) {
    finish();
    throw error;
  }

  return (committed: boolean) => {
    if (committed) return finish();
    return Promise.resolve()
      .then(() => socket.leave(gameId))
      .finally(finish);
  };
}
