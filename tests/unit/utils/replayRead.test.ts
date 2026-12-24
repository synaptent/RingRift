import { readWithDeadline } from '../../../src/client/utils/replayRead';

describe('readWithDeadline pre-aborted signal, listener cleanup, and synchronous start', () => {
  afterEach(() => {
    jest.useRealTimers();
  });

  it('invokes read(signal) synchronously before awaiting microtasks', async () => {
    const controller = new AbortController();
    let startedSync = false;
    const promise = readWithDeadline(controller, 'Timed out.', async () => {
      startedSync = true;
      return 'ok';
    });
    expect(startedSync).toBe(true);
    await expect(promise).resolves.toBe('ok');
  });

  it('rejects immediately without calling read when controller.signal is already aborted', async () => {
    jest.useFakeTimers();
    const controller = new AbortController();
    controller.abort();

    const read = jest.fn(() => new Promise<string>(() => {}));
    await expect(readWithDeadline(controller, 'Timed out.', read)).rejects.toThrow('Timed out.');
    expect(read).not.toHaveBeenCalled();
    expect(jest.getTimerCount()).toBe(0);
  });

  it('removes its abort listener once the underlying read resolves', async () => {
    const controller = new AbortController();
    const addSpy = jest.spyOn(controller.signal, 'addEventListener');
    const removeSpy = jest.spyOn(controller.signal, 'removeEventListener');

    const value = await readWithDeadline(controller, 'Timed out.', async () => 'ok');
    expect(value).toBe('ok');
    expect(addSpy).toHaveBeenCalledTimes(1);
    expect(removeSpy).toHaveBeenCalledTimes(1);
    expect(removeSpy.mock.calls[0]?.[0]).toBe('abort');
    expect(removeSpy.mock.calls[0]?.[1]).toBe(addSpy.mock.calls[0]?.[1]);
  });

  it('cleans up timer and abort listener when read throws synchronously', async () => {
    jest.useFakeTimers();
    const controller = new AbortController();
    const removeSpy = jest.spyOn(controller.signal, 'removeEventListener');

    await expect(
      readWithDeadline(controller, 'Timed out.', () => {
        throw new Error('sync boom');
      })
    ).rejects.toThrow('sync boom');

    expect(jest.getTimerCount()).toBe(0);
    expect(removeSpy).toHaveBeenCalledTimes(1);

    // Aborting later must not trigger an unhandled rejection from a detached race promise.
    controller.abort();
    await Promise.resolve();
  });
});
