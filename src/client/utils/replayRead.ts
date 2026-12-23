const REPLAY_READ_TIMEOUT_MS = 15_000;

// Register before starting the transport. A stalled adapter may ignore abort.
export async function readWithDeadline<T>(
  controller: AbortController,
  message: string,
  read: (signal: AbortSignal) => Promise<T>
): Promise<T> {
  const { signal } = controller;
  const timer = setTimeout(() => controller.abort(), REPLAY_READ_TIMEOUT_MS);
  const stopped = new Promise<never>((_, reject) => {
    signal.addEventListener(
      'abort',
      () => {
        // Dispose of the timer during unmount, before the next promise turn.
        clearTimeout(timer);
        reject(new Error(message));
      },
      { once: true }
    );
  });
  try {
    return await Promise.race([read(signal), stopped]);
  } finally {
    clearTimeout(timer);
  }
}
