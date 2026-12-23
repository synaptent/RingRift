import { act, renderHook } from '@testing-library/react';
import {
  useTutorialHints,
  type UseTutorialHintsOptions,
} from '../../../src/client/hooks/useTutorialHints';
import { createTestGameState } from '../../utils/fixtures';

describe('tutorial hint lifecycle', () => {
  const game = createTestGameState({ id: 'tutorial', currentPhase: 'movement' });
  const initialProps: UseTutorialHintsOptions = {
    gameState: game,
    isLearnMode: true,
    hintsEnabled: true,
    seenPhases: [],
  };

  it('returns the matching hint and teaching topic from the first render of each phase', () => {
    const renders: unknown[] = [];
    const { rerender } = renderHook(
      (props: UseTutorialHintsOptions) => {
        const hints = useTutorialHints(props);
        renders.push([hints.currentHint?.phase, hints.getTeachingTopic()]);
      },
      { initialProps }
    );
    expect(renders[0]).toEqual(['movement', 'stack_movement']);
    renders.length = 0;
    rerender({ ...initialProps, gameState: { ...game, currentPhase: 'capture' } });
    expect(renders[0]).toEqual(['capture', 'capturing']);
  });

  it.each([{ hintsEnabled: false }, { isLearnMode: false }, { gameState: null }])(
    'restores an unseen hint after %j in the same phase',
    (hidden) => {
      const { result, rerender } = renderHook(useTutorialHints, { initialProps });
      rerender({ ...initialProps, ...hidden });
      expect(result.current.currentHint).toBeNull();
      expect(result.current.getTeachingTopic()).toBeNull();
      rerender(initialProps);
      expect(result.current.currentHint?.phase).toBe('movement');
    }
  );

  it('keeps an ordinary dismissal for this phase but lets another game teach it', () => {
    const { result, rerender } = renderHook(useTutorialHints, { initialProps });
    act(() => result.current.dismissHint());
    rerender({ ...initialProps, gameState: { ...game } });
    expect(result.current.currentHint).toBeNull();
    rerender({ ...initialProps, gameState: { ...game, id: 'second' } });
    expect(result.current.currentHint?.phase).toBe('movement');
  });

  it('responds to a progress change or reset without requiring a move', () => {
    const { result, rerender } = renderHook(useTutorialHints, { initialProps });
    const seen = { ...initialProps, seenPhases: ['movement'] };
    rerender(seen);
    expect(result.current.currentHint).toBeNull();
    rerender({ ...seen, hintsEnabled: false });
    rerender(seen);
    expect(result.current.getTeachingTopic()).toBeNull();
    rerender(initialProps);
    expect(result.current.getTeachingTopic()).toBe('stack_movement');
  });

  it('keeps recorded phases hidden after a restart and never teaches game_over', () => {
    const { result, rerender } = renderHook(useTutorialHints, { initialProps });
    act(() => result.current.dismissHint());
    rerender({ ...initialProps, seenPhases: ['movement'], gameState: { ...game, id: 'second' } });
    expect(result.current.currentHint).toBeNull();
    rerender({ ...initialProps, gameState: { ...game, currentPhase: 'ring_placement' } });
    expect(result.current.currentHint?.phase).toBe('ring_placement');
    rerender({ ...initialProps, gameState: { ...game, currentPhase: 'game_over' } });
    expect(result.current.currentHint).toBeNull();
    expect(result.current.getTeachingTopic()).toBeNull();
  });
});
