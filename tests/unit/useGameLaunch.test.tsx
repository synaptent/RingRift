import React from 'react';
import { render, renderHook } from '@testing-library/react';
import { useGameLaunch, type LaunchStage } from '../../src/client/hooks/useGameLaunch';

type Deferred<T> = {
  promise: Promise<T>;
  resolve: (value: T) => void;
  reject: (error: Error) => void;
};

function deferred<T>(): Deferred<T> {
  let resolve!: (value: T) => void;
  let reject!: (error: Error) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}

function setup() {
  const onStage = jest.fn<void, [LaunchStage]>();
  const hook = renderHook(
    ({ stage }: { stage: (stage: LaunchStage) => void }) => useGameLaunch(stage),
    { initialProps: { stage: onStage } }
  );
  return { onStage, ...hook };
}

describe('useGameLaunch', () => {
  describe('run', () => {
    it('calls the action once with a signal that is not aborted and reports checking, then null', async () => {
      const { result, onStage } = setup();
      const signals: AbortSignal[] = [];
      const abortedAtCall: boolean[] = [];
      const pending = deferred<string>();

      const run = result.current.run((signal) => {
        signals.push(signal);
        abortedAtCall.push(signal.aborted);
        return pending.promise;
      });

      expect(signals).toHaveLength(1);
      expect(signals[0]).toBeInstanceOf(AbortSignal);
      expect(abortedAtCall).toStrictEqual([false]);
      expect(onStage.mock.calls).toStrictEqual([['checking']]);

      pending.resolve('done');
      await expect(run).resolves.toBe('done');

      expect(signals[0].aborted).toBe(false);
      expect(onStage.mock.calls).toStrictEqual([['checking'], [null]]);
    });

    it('resolves to the very object the action resolved with', async () => {
      const { result } = setup();
      const value = { gameId: 'g-1' };

      const outcome = await result.current.run(() => Promise.resolve(value));

      expect(outcome).toBe(value);
    });

    it('rejects with the same error when the action rejects, returns the stage to null and allows a new run', async () => {
      const { result, onStage } = setup();
      const error = new Error('action failed');

      await expect(result.current.run(() => Promise.reject(error))).rejects.toBe(error);
      expect(onStage.mock.calls).toStrictEqual([['checking'], [null]]);

      await expect(result.current.run(() => Promise.resolve('next'))).resolves.toBe('next');
      expect(onStage.mock.calls).toStrictEqual([['checking'], [null], ['checking'], [null]]);
    });

    it('resolves to null without calling its action or reporting a stage while another run is pending, and works again after the first settles', async () => {
      const { result, onStage } = setup();
      const first = deferred<string>();
      const secondAction = jest.fn(() => Promise.resolve('second'));

      const firstRun = result.current.run(() => first.promise);
      await expect(result.current.run(secondAction)).resolves.toBeNull();

      expect(secondAction).toHaveBeenCalledTimes(0);
      expect(onStage.mock.calls).toStrictEqual([['checking']]);

      first.resolve('first');
      await expect(firstRun).resolves.toBe('first');
      await expect(result.current.run(secondAction)).resolves.toBe('second');

      expect(secondAction).toHaveBeenCalledTimes(1);
      expect(onStage.mock.calls).toStrictEqual([['checking'], [null], ['checking'], [null]]);
    });
  });

  describe('submitting', () => {
    it('reports creating once when given the signal of the run in progress', async () => {
      const { result, onStage } = setup();
      const pending = deferred<string>();
      let runSignal!: AbortSignal;

      const run = result.current.run((signal) => {
        runSignal = signal;
        return pending.promise;
      });
      result.current.submitting(runSignal);

      expect(onStage.mock.calls).toStrictEqual([['checking'], ['creating']]);

      pending.resolve('done');
      await run;
    });

    it('reports nothing for the signal of another controller', async () => {
      const { result, onStage } = setup();
      const pending = deferred<string>();

      const run = result.current.run(() => pending.promise);
      result.current.submitting(new AbortController().signal);

      expect(onStage.mock.calls).toStrictEqual([['checking']]);

      pending.resolve('done');
      await run;
    });

    it('reports nothing for the signal of a run that has settled', async () => {
      const { result, onStage } = setup();
      let runSignal!: AbortSignal;

      await result.current.run((signal) => {
        runSignal = signal;
        return Promise.resolve('done');
      });
      result.current.submitting(runSignal);

      expect(onStage.mock.calls).toStrictEqual([['checking'], [null]]);
    });

    it('reports nothing when no run exists', () => {
      const { result, onStage } = setup();

      result.current.submitting(new AbortController().signal);

      expect(onStage.mock.calls).toStrictEqual([]);
    });
  });

  describe('cancel', () => {
    it('aborts the signal, reports null once and resolves the run to null even if the action later resolves with a value', async () => {
      const { result, onStage } = setup();
      const pending = deferred<string>();
      let runSignal!: AbortSignal;

      const run = result.current.run((signal) => {
        runSignal = signal;
        return pending.promise;
      });
      result.current.cancel();

      expect(runSignal.aborted).toBe(true);
      expect(onStage.mock.calls).toStrictEqual([['checking'], [null]]);

      pending.resolve('late value');
      await expect(run).resolves.toBeNull();

      expect(onStage.mock.calls).toStrictEqual([['checking'], [null]]);
    });

    it('rejects the cancelled run with the error when the action rejects after the cancel', async () => {
      const { result, onStage } = setup();
      const pending = deferred<string>();
      const error = new Error('late failure');

      const run = result.current.run(() => pending.promise);
      result.current.cancel();
      pending.reject(error);

      await expect(run).rejects.toBe(error);
      expect(onStage.mock.calls).toStrictEqual([['checking'], [null]]);
    });

    it('lets a new run start before the cancelled action settles, and the late settling of the old run neither ends the new run nor reports a stage', async () => {
      const { result, onStage } = setup();
      const oldAction = deferred<string>();
      const newAction = deferred<string>();
      const blockedAction = jest.fn(() => Promise.resolve('blocked'));

      const oldRun = result.current.run(() => oldAction.promise);
      result.current.cancel();
      const newRun = result.current.run(() => newAction.promise);
      expect(onStage.mock.calls).toStrictEqual([['checking'], [null], ['checking']]);

      oldAction.resolve('old');
      await expect(oldRun).resolves.toBeNull();
      expect(onStage.mock.calls).toStrictEqual([['checking'], [null], ['checking']]);

      await expect(result.current.run(blockedAction)).resolves.toBeNull();
      expect(blockedAction).toHaveBeenCalledTimes(0);

      newAction.resolve('new');
      await expect(newRun).resolves.toBe('new');
      expect(onStage.mock.calls).toStrictEqual([['checking'], [null], ['checking'], [null]]);
    });

    it('does nothing when no run is pending', () => {
      const { result, onStage } = setup();

      expect(() => result.current.cancel()).not.toThrow();

      expect(onStage.mock.calls).toStrictEqual([]);
    });
  });

  describe('unmount', () => {
    it('aborts the signal, reports no stage after the unmount and resolves the run to null', async () => {
      const { result, onStage, unmount } = setup();
      const pending = deferred<string>();
      let runSignal!: AbortSignal;

      const run = result.current.run((signal) => {
        runSignal = signal;
        return pending.promise;
      });
      unmount();

      expect(runSignal.aborted).toBe(true);
      expect(onStage.mock.calls).toStrictEqual([['checking']]);

      pending.resolve('late value');
      await expect(run).resolves.toBeNull();

      expect(onStage.mock.calls).toStrictEqual([['checking']]);
    });

    it('returns null from run after the unmount without calling the action', async () => {
      const { result, onStage, unmount } = setup();
      const action = jest.fn(() => Promise.resolve('value'));
      unmount();

      await expect(result.current.run(action)).resolves.toBeNull();

      expect(action).toHaveBeenCalledTimes(0);
      expect(onStage.mock.calls).toStrictEqual([]);
    });
  });

  describe('without an onStage argument', () => {
    it('runs, submits, cancels and unmounts without throwing', async () => {
      const { result, unmount } = renderHook(() => useGameLaunch());
      let runSignal!: AbortSignal;

      await expect(
        result.current.run((signal) => {
          runSignal = signal;
          result.current.submitting(signal);
          return Promise.resolve('value');
        })
      ).resolves.toBe('value');
      expect(runSignal.aborted).toBe(false);

      const pending = deferred<string>();
      const cancelled = result.current.run(() => pending.promise);
      expect(() => result.current.cancel()).not.toThrow();
      pending.resolve('late value');
      await expect(cancelled).resolves.toBeNull();

      const unfinished = deferred<string>();
      const aborted = result.current.run(() => unfinished.promise);
      expect(() => unmount()).not.toThrow();
      unfinished.resolve('late value');
      await expect(aborted).resolves.toBeNull();
    });
  });

  describe('identity and a changed onStage', () => {
    it('returns the same object across re-renders with the same onStage', () => {
      const { result, rerender, onStage } = setup();
      const first = result.current;

      rerender({ stage: onStage });

      expect(result.current).toBe(first);
    });

    // NOTE(owner): src/client/hooks/useGameLaunch.ts:36 lists onStage as the useMemo dependency,
    // so a new onStage function yields a new launch object, and the effect cleanup at lines
    // 40-43 runs for the old one (mounted.current = false at line 41, then launch.cancel() at 42). Verified here:
    // the in-flight run is aborted and resolves to null, and neither the old nor the new onStage
    // is called with null, because cancel() checks mounted.current at line 33 after the cleanup
    // set it to false. A caller whose onStage identity changes during a run is therefore left
    // without the null stage; callers today: SandboxGameHost.tsx:529 passes setLaunchStage
    // (declared by useState at SandboxGameHost.tsx:528) and LobbyPage.tsx:469 passes nothing.
    // Whether setLaunchStage keeps its identity across renders was not tested here.
    it('aborts a run in flight when onStage changes, reports no stage to either function, and lets a new run start with the new function', async () => {
      const oldStage = jest.fn<void, [LaunchStage]>();
      const newStage = jest.fn<void, [LaunchStage]>();
      const { result, rerender } = renderHook(
        ({ stage }: { stage: (stage: LaunchStage) => void }) => useGameLaunch(stage),
        { initialProps: { stage: oldStage } }
      );
      const oldLaunch = result.current;
      const pending = deferred<string>();
      let runSignal!: AbortSignal;

      const run = oldLaunch.run((signal) => {
        runSignal = signal;
        return pending.promise;
      });
      rerender({ stage: newStage });

      expect(result.current).not.toBe(oldLaunch);
      expect(runSignal.aborted).toBe(true);
      expect(oldStage.mock.calls).toStrictEqual([['checking']]);
      expect(newStage.mock.calls).toStrictEqual([]);

      pending.resolve('late value');
      await expect(run).resolves.toBeNull();
      expect(oldStage.mock.calls).toStrictEqual([['checking']]);
      expect(newStage.mock.calls).toStrictEqual([]);

      await expect(result.current.run(() => Promise.resolve('next'))).resolves.toBe('next');
      expect(oldStage.mock.calls).toStrictEqual([['checking']]);
      expect(newStage.mock.calls).toStrictEqual([['checking'], [null]]);
    });
  });

  describe('under React.StrictMode', () => {
    // The hook is rendered inside an explicit <React.StrictMode> element, so that its effect
    // mounts, cleans up and mounts again. A probe run in scratch with renderHook logged
    // mount, cleanup, mount for `wrapper: React.StrictMode` (the component itself) and a single
    // mount for `wrapper: ({ children }) => <React.StrictMode>{children}</React.StrictMode>`.
    it('can run after mount, because the simulated remount sets the mounted flag again', async () => {
      const onStage = jest.fn<void, [LaunchStage]>();
      const launchRef: { current: ReturnType<typeof useGameLaunch> | null } = { current: null };
      function Probe() {
        launchRef.current = useGameLaunch(onStage);
        return null;
      }

      render(
        <React.StrictMode>
          <Probe />
        </React.StrictMode>
      );

      await expect(launchRef.current?.run(() => Promise.resolve('value'))).resolves.toBe('value');

      expect(onStage.mock.calls).toStrictEqual([['checking'], [null]]);
    });
  });
});
