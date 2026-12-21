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

describe('recovery request identity', () => {
  const left = { id: 'left' } as Move;
  const right = { id: 'right' } as Move;
  const choices = [left, right];

  function setup(game: unknown, decision: number | string) {
    const hook = renderHook((props) => useRecoveryChoice(props.game, props.decision), {
      initialProps: { game, decision },
    });
    function open() {
      let answer!: Promise<Move | null>;
      act(() => {
        answer = hook.result.current.requestRecoveryChoice(choices);
      });
      return answer;
    }
    return { ...hook, open };
  }

  it.each(['cancel', 'choose'])(
    'ignores an old %s for an identical replacement list',
    async (event) => {
      const { result, open } = setup('room', 'connected|active|1|movement|8');
      const first = open();
      const old = result.current.resolveRecoveryChoice;
      const second = open();
      await expect(first).resolves.toBeNull();
      act(() => old(event === 'cancel' ? null : left));
      expect(result.current.recoveryChoicePromptOpen).toBe(true);
      act(() => result.current.resolveRecoveryChoice(right));
      await expect(second).resolves.toBe(right);
    }
  );

  it.each(['game', 'decision'])(
    'ignores a late request and answer from the previous %s',
    async (change) => {
      const engine = {};
      const { result, rerender, open } = setup(engine, 1);
      const previous = open();
      const old = result.current;
      rerender({ game: change === 'game' ? {} : engine, decision: change === 'decision' ? 2 : 1 });
      await expect(previous).resolves.toBeNull();
      const current = open();
      let late!: Promise<Move | null>;
      act(() => {
        late = old.requestRecoveryChoice([left]);
        old.resolveRecoveryChoice(null);
      });
      expect(result.current.recoveryChoices).toEqual(choices);
      act(() => result.current.resolveRecoveryChoice(right));
      await expect(current).resolves.toBe(right);
      await expect(late).resolves.toBeNull();
    }
  );

  it('retires a request made before a same-tick change and accepts the next cancel', async () => {
    const { result, rerender, open } = setup('room', 'connected|active|1|movement|8');
    let pending!: Promise<Move | null>;
    act(() => {
      pending = result.current.requestRecoveryChoice(choices);
      rerender({ game: 'room', decision: 'connected|active|1|movement|9' });
    });
    await expect(pending).resolves.toBeNull();
    const next = open();
    act(() => result.current.resolveRecoveryChoice(null));
    await expect(next).resolves.toBeNull();
    expect(result.current.recoveryChoicePromptOpen).toBe(false);
  });

  it('closes on an empty list and refuses moves absent from the original options', async () => {
    const { result, open } = setup({}, 1);
    const pending = open();
    act(() => result.current.resolveRecoveryChoice({ ...left }));
    expect(result.current.recoveryChoicePromptOpen).toBe(true);
    let empty!: Promise<Move | null>;
    act(() => {
      empty = result.current.requestRecoveryChoice([]);
    });
    await expect(pending).resolves.toBeNull();
    await expect(empty).resolves.toBeNull();
    expect(result.current.recoveryChoicePromptOpen).toBe(false);
  });
});
