import { act, renderHook } from '@testing-library/react';
import type { Move } from '../../../src/shared/types/game';
import { useRecoveryChoice } from '../../../src/client/hooks/useRecoveryChoice';

it('cancels a replaced or stale decision and never sends a prior selection', async () => {
  const hook = renderHook(({ turn }) => useRecoveryChoice('game', turn), {
    initialProps: { turn: 1 },
  });
  const old = { id: 'old' } as Move;
  const next = { id: 'next' } as Move;
  let p!: Promise<Move | null>, q!: Promise<Move | null>;
  act(() => {
    p = hook.result.current.requestRecoveryChoice([old]);
  });
  act(() => {
    q = hook.result.current.requestRecoveryChoice([next]);
  });
  await expect(p).resolves.toBeNull();
  act(() => {
    hook.result.current.resolveRecoveryChoice(old);
  });
  expect(hook.result.current.recoveryChoices).toEqual([next]);
  hook.rerender({ turn: 2 });
  await expect(q).resolves.toBeNull();
  expect(hook.result.current.recoveryChoicePromptOpen).toBe(false);
  act(() => {
    p = hook.result.current.requestRecoveryChoice([next]);
  });
  hook.unmount();
  await expect(p).resolves.toBeNull();
});
