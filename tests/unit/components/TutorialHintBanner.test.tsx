import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { TutorialHintBanner } from '../../../src/client/components/tutorial/TutorialHintBanner';
import type { TutorialHint } from '../../../src/client/hooks/useTutorialHints';

const movement: TutorialHint = {
  phase: 'movement',
  title: 'Movement',
  message: 'First hint',
  topic: 'stack_movement',
  icon: '',
};
const capture: TutorialHint = {
  phase: 'capture',
  title: 'Capture',
  message: 'Second hint',
  topic: 'capturing',
  icon: '',
};
function actions() {
  return { onDismiss: jest.fn(), onDisableHints: jest.fn(), onLearnMore: jest.fn() };
}

describe('tutorial banner transitions', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('opens Learn More immediately without starting an exit', () => {
    const handlers = actions();
    render(<TutorialHintBanner hint={movement} {...handlers} />);
    fireEvent.click(screen.getByRole('button', { name: 'Learn More' }));
    expect(handlers.onLearnMore).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: 'Got it' })).toBeEnabled();
  });

  describe.each([
    ['Got it', 'onDismiss', 'onDisableHints'],
    ["Don't show hints", 'onDisableHints', 'onDismiss'],
  ] as const)('%s', (name, selected, other) => {
    it('delivers the original action exactly once after 250 ms across rerenders', () => {
      const first = actions();
      const next = actions();
      const { rerender } = render(<TutorialHintBanner hint={movement} {...first} />);
      const button = screen.getByRole('button', { name });
      fireEvent.click(button);
      fireEvent.click(button);
      fireEvent.click(screen.getByRole('button', { name: 'Learn More' }));
      expect(first.onLearnMore).not.toHaveBeenCalled();
      act(() => {
        jest.advanceTimersByTime(249);
      });
      rerender(<TutorialHintBanner hint={{ ...movement }} {...next} />);
      expect(first[selected]).not.toHaveBeenCalled();
      act(() => {
        jest.advanceTimersByTime(1);
      });
      expect(first[selected]).toHaveBeenCalledTimes(1);
      expect(first[other]).not.toHaveBeenCalled();
      expect(next[selected]).not.toHaveBeenCalled();
    });

    it('commits the old choice without disabling a replacement hint', () => {
      const first = actions();
      const next = actions();
      const { rerender, container } = render(<TutorialHintBanner hint={movement} {...first} />);
      fireEvent.click(screen.getByRole('button', { name }));
      act(() => {
        jest.advanceTimersByTime(80);
      });
      rerender(<TutorialHintBanner hint={capture} {...next} />);
      expect(screen.getByRole('heading', { name: 'Capture' })).toBeInTheDocument();
      for (const button of screen.getAllByRole('button')) expect(button).toBeEnabled();
      expect(container.firstElementChild).not.toHaveClass('animate-out');
      expect(first[selected]).toHaveBeenCalledTimes(1);
      fireEvent.click(screen.getByRole('button', { name: 'Learn More' }));
      expect(next.onLearnMore).toHaveBeenCalledTimes(1);
      act(() => {
        jest.advanceTimersByTime(500);
      });
      expect(first[selected]).toHaveBeenCalledTimes(1);
      expect(next[selected]).not.toHaveBeenCalled();
    });

    it('flushes only the chosen action on unmount and leaves no timer', () => {
      const handlers = actions();
      const { unmount } = render(<TutorialHintBanner hint={movement} {...handlers} />);
      fireEvent.click(screen.getByRole('button', { name }));
      unmount();
      expect(handlers[selected]).toHaveBeenCalledTimes(1);
      expect(jest.getTimerCount()).toBe(0);
      act(() => {
        jest.advanceTimersByTime(500);
      });
      expect(handlers[selected]).toHaveBeenCalledTimes(1);
      expect(handlers[other]).not.toHaveBeenCalled();
    });
  });
});
