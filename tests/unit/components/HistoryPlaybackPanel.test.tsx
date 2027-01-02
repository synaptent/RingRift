import React from 'react';
import { render, screen, fireEvent, act } from '@testing-library/react';
import '@testing-library/jest-dom';
import { BoardControlsOverlay } from '../../../src/client/components/BoardControlsOverlay';
import { Dialog } from '../../../src/client/components/ui/Dialog';
import { HistoryPlaybackPanel } from '../../../src/client/components/HistoryPlaybackPanel';

describe('HistoryPlaybackPanel', () => {
  const defaultProps = {
    totalMoves: 10,
    currentMoveIndex: 5,
    isViewingHistory: true,
    onMoveIndexChange: jest.fn(),
    onExitHistoryView: jest.fn(),
    onEnterHistoryView: jest.fn(),
  };

  beforeEach(() => {
    jest.clearAllMocks();
    jest.useFakeTimers();
  });

  afterEach(() => {
    jest.useRealTimers();
  });

  describe('focus after a history seek', () => {
    it.each([
      ['Step back', 1, 0],
      ['Step forward', 9, 10],
      ['Jump to start', 5, 0],
      ['Jump to end', 5, 10],
    ] as const)('keeps the scrubber reachable when %s disables itself', (label, from, to) => {
      const frame = (index: number) => (
        <HistoryPlaybackPanel {...defaultProps} currentMoveIndex={index} />
      );
      const { rerender } = render(frame(from));
      const control = screen.getByLabelText(label);
      control.focus();
      fireEvent.click(control);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[to]]);
      expect(control).toHaveFocus();
      rerender(frame(to));
      expect(control).toBeDisabled();
      expect(screen.getByRole('slider', { name: 'Move scrubber' })).toHaveFocus();
    });

    it.each([
      ['Step forward', 9, 10, 1, 1],
      ['Step back', 1, 0, 1, 1],
      ['Step forward', 5, 6, 1, 0],
      ['Step back', 5, 4, 1, 0],
      ['Step forward', 9, 10, 0, 0],
      ['Step back', 1, 0, 0, 0],
    ] as const)(
      'reveals a review endpoint only after a pointer step (%s from %i to %i, detail %i)',
      (label, from, to, detail, reveals) => {
        const reveal = jest.fn();
        const frame = (index: number) => (
          <HistoryPlaybackPanel
            {...defaultProps}
            reviewOnly
            currentMoveIndex={index}
            onPointerJump={reveal}
          />
        );
        const { rerender } = render(frame(from));
        const button = screen.getByLabelText(label);
        button.focus();
        fireEvent.click(button, { detail });
        expect(reveal).not.toHaveBeenCalled();
        rerender(frame(to));
        expect(reveal).toHaveBeenCalledTimes(reveals);
        if (to === 0 || to === 10) expect(screen.getByLabelText('Move scrubber')).toHaveFocus();
      }
    );

    it.each([0, 5, 10])('shows the board once when tapping Play from %i', (from) => {
      const reveal = jest.fn();
      function Review() {
        const [move, setMove] = React.useState(from);
        return (
          <Dialog isOpen onClose={jest.fn()} ariaLabel="Review">
            <HistoryPlaybackPanel
              {...defaultProps}
              reviewOnly
              currentMoveIndex={move}
              onMoveIndexChange={setMove}
              onPointerJump={reveal}
            />
          </Dialog>
        );
      }

      render(<Review />);
      fireEvent.click(screen.getByLabelText('Play'), { detail: 1 });
      expect(reveal).toHaveBeenCalledTimes(1);
      act(() => jest.advanceTimersByTime(1000));
      expect(screen.getByText(`Move ${from === 10 ? 1 : from + 1} of 10`)).toBeInTheDocument();
      fireEvent.click(screen.getByLabelText('Pause'), { detail: 1 });
      fireEvent.click(screen.getByLabelText('Play'), { detail: 0 });
      expect(reveal).toHaveBeenCalledTimes(1);
    });

    it('keeps keyboard control when the return button disappears', () => {
      const { rerender } = render(<HistoryPlaybackPanel {...defaultProps} />);
      const back = screen.getByRole('button', { name: 'Back to the game' });
      back.focus();
      fireEvent.click(back);
      expect(defaultProps.onExitHistoryView).toHaveBeenCalledTimes(1);
      rerender(
        <HistoryPlaybackPanel {...defaultProps} currentMoveIndex={10} isViewingHistory={false} />
      );
      expect(screen.getByLabelText('Move scrubber')).toHaveFocus();
    });

    it('leaves focus with the player during a late seek', () => {
      const frame = (index: number) => (
        <>
          <button>Other action</button>
          <HistoryPlaybackPanel {...defaultProps} currentMoveIndex={index} />
        </>
      );
      const { rerender } = render(frame(5));
      const jump = screen.getByLabelText('Jump to end');
      jump.focus();
      fireEvent.click(jump);
      const other = screen.getByText('Other action');
      other.focus();
      rerender(frame(10));
      expect(other).toHaveFocus();
    });

    it('retains focus on a step button that still works', () => {
      const { rerender } = render(<HistoryPlaybackPanel {...defaultProps} />);
      const next = screen.getByLabelText('Step forward');
      next.focus();
      fireEvent.click(next);
      rerender(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={6} />);
      expect(next).toHaveFocus();
    });
  });

  it('leaves keyboard events with a modal or disabled history', () => {
    const { rerender } = render(
      <>
        <HistoryPlaybackPanel {...defaultProps} />
        <div role="dialog" aria-modal="true">
          <button>Review</button>
        </div>
      </>
    );
    fireEvent.keyDown(screen.getByText('Review'), { key: 'ArrowLeft' });
    expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
    rerender(<HistoryPlaybackPanel {...defaultProps} hasSnapshots={false} />);
    fireEvent.keyDown(window, { key: 'ArrowLeft' });
    expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
  });

  it('renders when visible and has moves', () => {
    render(<HistoryPlaybackPanel {...defaultProps} />);

    expect(screen.getByText('Look back')).toBeInTheDocument();
    expect(screen.getByLabelText('Move scrubber')).toBeInTheDocument();
  });

  it('does not render when visible is false', () => {
    render(<HistoryPlaybackPanel {...defaultProps} visible={false} />);

    expect(screen.queryByText('Look back')).not.toBeInTheDocument();
  });

  it('does not render when totalMoves is 0', () => {
    render(<HistoryPlaybackPanel {...defaultProps} totalMoves={0} />);

    expect(screen.queryByText('Look back')).not.toBeInTheDocument();
  });

  it('shows Back to the game button when viewing history', () => {
    render(<HistoryPlaybackPanel {...defaultProps} />);

    expect(screen.getByText('Back to the game')).toBeInTheDocument();
  });

  it('hides Back to the game button when not viewing history', () => {
    render(<HistoryPlaybackPanel {...defaultProps} isViewingHistory={false} />);

    expect(screen.queryByText('Back to the game')).not.toBeInTheDocument();
  });

  it('calls onExitHistoryView when Back to the game is clicked', () => {
    render(<HistoryPlaybackPanel {...defaultProps} />);

    fireEvent.click(screen.getByText('Back to the game'));
    expect(defaultProps.onExitHistoryView).toHaveBeenCalledTimes(1);
  });

  it('displays current move position in scrubber', () => {
    render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={3} totalMoves={10} />);

    expect(screen.getByText('Move 3 of 10')).toBeInTheDocument();
  });

  it('shows total moves when not viewing history', () => {
    render(
      <HistoryPlaybackPanel
        {...defaultProps}
        isViewingHistory={false}
        currentMoveIndex={3}
        totalMoves={10}
      />
    );

    expect(screen.getByText('Move 10 of 10')).toBeInTheDocument();
  });

  describe('holding a key on the timeline', () => {
    it.each([false, true])('keeps Play and step single-press (review only %s)', (reviewOnly) => {
      render(<HistoryPlaybackPanel {...defaultProps} reviewOnly={reviewOnly} />);
      const play = screen.getByRole('button', { name: 'Play' });
      const step = screen.getByRole('button', { name: 'Step forward' });
      expect(fireEvent.keyDown(play, { key: 'Enter' })).toBe(true);
      fireEvent.click(play);
      expect(play).toHaveAccessibleName('Pause');
      expect(fireEvent.keyDown(play, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyDown(step, { key: 'Enter', repeat: true })).toBe(false);
      expect(fireEvent.keyDown(step, { key: 'Enter' })).toBe(true);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
    });

    it('still permits repeated arrow steps and native slider keys', () => {
      render(<HistoryPlaybackPanel {...defaultProps} />);
      const step = screen.getByRole('button', { name: 'Step forward' });
      fireEvent.keyDown(step, { key: 'ArrowRight', repeat: true });
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6]]);
      const slider = screen.getByLabelText('Move scrubber');
      expect(fireEvent.keyDown(slider, { key: 'ArrowRight', repeat: true })).toBe(true);
      expect(fireEvent.keyDown(slider, { key: 'Enter', repeat: true })).toBe(true);
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledTimes(1);
    });
  });

  describe('playback controls', () => {
    it('step back button calls onMoveIndexChange with decremented index', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={5} />);

      fireEvent.click(screen.getByLabelText('Step back'));
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(4);
    });

    it('step forward button calls onMoveIndexChange with incremented index', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={5} totalMoves={10} />);

      fireEvent.click(screen.getByLabelText('Step forward'));
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(6);
    });

    it('jump to start button moves to index 0', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={5} />);

      fireEvent.click(screen.getByLabelText('Jump to start'));
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(0);
    });

    it('jump to end button moves to totalMoves', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={5} totalMoves={10} />);

      fireEvent.click(screen.getByLabelText('Jump to end'));
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(10);
    });

    it('step back is disabled at index 0', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={0} />);

      expect(screen.getByLabelText('Step back')).toBeDisabled();
    });

    it('step forward is disabled at totalMoves', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={10} totalMoves={10} />);

      expect(screen.getByLabelText('Step forward')).toBeDisabled();
    });

    it('entering history mode when stepping from non-history view', () => {
      render(
        <HistoryPlaybackPanel {...defaultProps} isViewingHistory={false} currentMoveIndex={5} />
      );

      fireEvent.click(screen.getByLabelText('Step back'));

      expect(defaultProps.onEnterHistoryView).toHaveBeenCalled();
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(4);
    });
  });

  describe('scrubber', () => {
    it('calls onMoveIndexChange when scrubber value changes', () => {
      render(<HistoryPlaybackPanel {...defaultProps} />);

      const scrubber = screen.getByLabelText('Move scrubber');
      fireEvent.change(scrubber, { target: { value: '7' } });

      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(7);
    });

    it('enters history view when scrubbing from non-history state', () => {
      render(<HistoryPlaybackPanel {...defaultProps} isViewingHistory={false} />);

      const scrubber = screen.getByLabelText('Move scrubber');
      fireEvent.change(scrubber, { target: { value: '3' } });

      expect(defaultProps.onEnterHistoryView).toHaveBeenCalled();
    });
  });

  describe('speed controls', () => {
    it('renders all speed options', () => {
      render(<HistoryPlaybackPanel {...defaultProps} />);

      expect(screen.getByText('0.5x')).toBeInTheDocument();
      expect(screen.getByText('1x')).toBeInTheDocument();
      expect(screen.getByText('2x')).toBeInTheDocument();
      expect(screen.getByText('5x')).toBeInTheDocument();
    });

    it('highlights the selected speed', () => {
      render(<HistoryPlaybackPanel {...defaultProps} />);

      // 1x is default selected
      const oneXButton = screen.getByText('1x');
      expect(oneXButton).toHaveAttribute('aria-pressed', 'true');
    });

    it('changes speed when a different speed is clicked', () => {
      render(<HistoryPlaybackPanel {...defaultProps} />);

      fireEvent.click(screen.getByText('2x'));

      expect(screen.getByText('2x')).toHaveAttribute('aria-pressed', 'true');
      expect(screen.getByText('1x')).toHaveAttribute('aria-pressed', 'false');
    });
  });

  it.each(['visibilitychange', 'pagehide', 'late notification'])(
    'keeps the last playback step from returning to live while away (%s)',
    (event) => {
      const hidden = jest.spyOn(document, 'hidden', 'get').mockReturnValue(false);
      try {
        render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={9} />);
        fireEvent.click(screen.getByLabelText('Play'));
        act(() => jest.advanceTimersByTime(999));
        if (event === 'pagehide') {
          fireEvent(window, new PageTransitionEvent('pagehide', { persisted: true }));
        } else {
          hidden.mockReturnValue(true);
          if (event === 'visibilitychange') fireEvent(document, new Event(event));
        }
        act(() => jest.advanceTimersByTime(1));
        hidden.mockReturnValue(false);
        if (event === 'pagehide') {
          fireEvent(window, new PageTransitionEvent('pageshow', { persisted: true }));
        }
        fireEvent(document, new Event('visibilitychange'));
        act(() => jest.advanceTimersByTime(2000));
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
        expect(screen.getByLabelText('Play')).toBeEnabled();
        fireEvent.click(screen.getByLabelText('Play'));
        act(() => jest.advanceTimersByTime(999));
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
        act(() => jest.advanceTimersByTime(1));
        expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[10]]);
      } finally {
        hidden.mockRestore();
      }
    }
  );

  describe('sandbox More panel', () => {
    function openTimeline() {
      // The sandbox returns to the live board when the last position is selected.
      const { container } = render(
        <details open>
          <summary>More</summary>
          <HistoryPlaybackPanel
            {...defaultProps}
            currentMoveIndex={9}
            onMoveIndexChange={(index) => {
              defaultProps.onMoveIndexChange(index);
              if (index === defaultProps.totalMoves) defaultProps.onExitHistoryView();
            }}
          />
        </details>
      );
      const more = container.querySelector('details');
      if (!more) throw new Error('Expected the sandbox disclosure');
      return more;
    }

    it('stops a final playback tick before the queued close event', () => {
      const more = openTimeline();
      fireEvent.click(screen.getByLabelText('Play'));
      act(() => jest.advanceTimersByTime(999));
      more.open = false;
      act(() => jest.advanceTimersByTime(1));
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
      more.open = true;
      expect(screen.getByLabelText('Play')).toBeEnabled();
      fireEvent.click(screen.getByLabelText('Step forward'));
      expect(defaultProps.onExitHistoryView).toHaveBeenCalledTimes(1);
    });

    it.each(['ArrowLeft', 'ArrowRight', 'Home', 'End', ' ', 'Escape'])(
      'leaves %p to the page while More is closed',
      (key) => {
        const more = openTimeline();
        more.open = false;
        expect(fireEvent.keyDown(window, { key })).toBe(true);
        act(() => jest.advanceTimersByTime(1000));
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
        expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
      }
    );

    it.each(['End', 'button'])(
      'returns to live exactly once on the final jump with %s',
      (action) => {
        openTimeline();
        if (action === 'End') fireEvent.keyDown(window, { key: 'End' });
        else fireEvent.click(screen.getByLabelText('Jump to end'));
        expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[10]]);
        expect(defaultProps.onExitHistoryView).toHaveBeenCalledTimes(1);
      }
    );
  });

  describe('playback callback lifetime', () => {
    const tick = (ms: number) =>
      act(() => {
        jest.advanceTimersByTime(ms);
      });
    function play() {
      fireEvent.click(screen.getByLabelText('Play'));
    }

    function startPlayback(index: number, reviewOnly = false) {
      function History() {
        const [step, setStep] = React.useState(index);
        return (
          <HistoryPlaybackPanel
            {...defaultProps}
            reviewOnly={reviewOnly}
            currentMoveIndex={step}
            isViewingHistory={reviewOnly || step < defaultProps.totalMoves}
            onMoveIndexChange={(next) => {
              defaultProps.onMoveIndexChange(next);
              setStep(next);
              // The sandbox returns to live play on the last step.
              if (!reviewOnly && next >= defaultProps.totalMoves) defaultProps.onExitHistoryView();
            }}
          />
        );
      }
      render(<History />);
      fireEvent.click(screen.getByText('5x'));
      play();
      tick(100);
    }

    it('returns from board controls and exits history only once on a held End key', () => {
      startPlayback(9);
      const opener = screen.getByLabelText('Pause');
      opener.focus();
      const help = render(<BoardControlsOverlay mode="sandbox" onClose={jest.fn()} />);
      const close = screen.getByLabelText('Close board controls');
      expect(close).toHaveFocus();
      fireEvent.keyDown(close, { key: 'End' });
      tick(200);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      help.unmount();
      expect(screen.getByLabelText('Play')).toHaveFocus();

      fireEvent.keyDown(opener, { key: 'End' });
      expect(screen.getByLabelText('Jump to end')).toBeDisabled();
      fireEvent.keyDown(opener, { key: 'End', repeat: true });
      tick(1000);
      expect(defaultProps.onExitHistoryView).toHaveBeenCalledTimes(1);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[10]]);
    });

    it('does not return the sandbox to live play behind a dialog', () => {
      startPlayback(9);
      const help = render(
        <div role="dialog" aria-modal="true">
          Controls
        </div>
      );
      tick(100);
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      help.unmount();
      tick(1000);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      play();
      tick(200);
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(10);
      expect(defaultProps.onExitHistoryView).toHaveBeenCalledTimes(1);
    });

    it('pauses a finished sidebar history behind a native dialog', () => {
      render(<HistoryPlaybackPanel {...defaultProps} reviewOnly shortcutScope="sidebar" />);
      play();
      tick(999);
      const modal = render(<dialog open>Settings</dialog>);
      tick(1);
      modal.unmount();
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      expect(screen.getByLabelText('Play')).toBeEnabled();
    });

    it('plays in the review dialog but pauses when another dialog covers it', () => {
      render(
        <Dialog isOpen onClose={jest.fn()} ariaLabel="Review">
          <HistoryPlaybackPanel {...defaultProps} reviewOnly />
        </Dialog>
      );
      play();
      tick(999);
      const help = render(
        <Dialog isOpen onClose={jest.fn()} ariaLabel="Controls">
          <button>Close</button>
        </Dialog>
      );
      tick(1);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      help.unmount();
      tick(1000);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      play();
      tick(1000);
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(6);
    });

    it.each([
      ['ArrowLeft', 4],
      ['ArrowRight', 6],
      ['Step back', 4],
      ['Step forward', 6],
      ['Move scrubber', 2],
    ] as const)('holds the move selected with %s until Play resumes', (control, selected) => {
      startPlayback(5);
      if (control === 'Move scrubber') {
        fireEvent.change(screen.getByLabelText(control), { target: { value: String(selected) } });
      } else if (control.startsWith('Arrow')) {
        fireEvent.keyDown(window, { key: control });
      } else {
        fireEvent.click(screen.getByLabelText(control));
      }
      tick(1000);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[selected]]);
      expect(screen.getByText('Move ' + selected + ' of 10')).toBeInTheDocument();

      play();
      tick(199);
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledTimes(1);
      tick(1);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[selected], [selected + 1]]);
    });

    it('keeps the penultimate move open instead of returning to live play', () => {
      startPlayback(8);
      fireEvent.click(screen.getByLabelText('Step forward'));
      tick(1000);
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
      expect(screen.getByText('Move 9 of 10')).toBeInTheDocument();
    });

    it('keeps playing when the player cannot step back from the opening', () => {
      startPlayback(0);
      fireEvent.keyDown(window, { key: 'ArrowLeft' });
      tick(100);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[1]]);
    });

    it('holds the selected review step and can then play to the end without leaving', () => {
      startPlayback(5, true);
      fireEvent.change(screen.getByLabelText('Move scrubber'), { target: { value: '9' } });
      tick(1000);
      expect(screen.getByText('Move 9 of 10')).toBeInTheDocument();
      play();
      tick(200);
      expect(screen.getByText('Move 10 of 10')).toBeInTheDocument();
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
    });

    it('advances on time using the latest callback without repeating a pending seek', () => {
      const moved = jest.fn();
      const panel = (version: number) => (
        <HistoryPlaybackPanel
          {...defaultProps}
          currentMoveIndex={0}
          onMoveIndexChange={(i) => moved(version, i)}
        />
      );
      const { rerender } = render(panel(0));
      play();
      for (let version = 1; version <= 7; version++) {
        tick(400);
        rerender(panel(version));
      }
      tick(200);
      expect(moved.mock.calls).toEqual([[2, 1]]);
    });

    it.each([1, 2])('finishes at %ix despite unrelated renders every 250ms', (speed) => {
      const moved = jest.fn();
      function Parent() {
        const [step, setStep] = React.useState(0);
        const [, renderTick] = React.useState(0);
        React.useEffect(() => {
          const timer = window.setInterval(() => renderTick((t) => t + 1), 250);
          return () => window.clearInterval(timer);
        }, []);
        return (
          <HistoryPlaybackPanel
            {...defaultProps}
            currentMoveIndex={step}
            onMoveIndexChange={(i) => {
              moved(i);
              setStep(i);
            }}
          />
        );
      }
      render(<Parent />);
      fireEvent.click(screen.getByText(speed + 'x'));
      play();
      for (let n = 1; n <= 40 / speed; n++) {
        tick(250);
        expect(moved).toHaveBeenCalledTimes(Math.floor((n * speed) / 4));
      }
      expect(moved.mock.calls.flat()).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
      expect(screen.getByText('Move 10 of 10')).toBeInTheDocument();
      expect(screen.getByLabelText('Play')).toBeInTheDocument();
      tick(3000);
      expect(moved).toHaveBeenCalledTimes(10);
    });

    it('does not repeat an outstanding advance when the playback speed changes', () => {
      const { rerender } = render(<HistoryPlaybackPanel {...defaultProps} />);
      play();
      tick(1000);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6]]);
      fireEvent.click(screen.getByText('5x'));
      tick(1000);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6]]);

      rerender(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={6} />);
      tick(199);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6]]);
      tick(1);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6], [7]]);
    });

    it('allows a deliberate retry after leaving the page with a pending advance', () => {
      render(<HistoryPlaybackPanel {...defaultProps} />);
      play();
      tick(1000);
      fireEvent.click(screen.getByText('2x'));
      act(() => {
        window.dispatchEvent(new Event('pagehide'));
      });
      tick(1000);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6]]);
      play();
      tick(500);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6], [6]]);
    });

    it('waits for a changed index before asking for another advance', () => {
      const { rerender } = render(<HistoryPlaybackPanel {...defaultProps} />);
      play();
      tick(3200);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6]]);
      rerender(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={6} />);
      tick(1000);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6], [7]]);
    });

    it.each(['Home', 'ArrowLeft', 'ArrowDown', 'PageDown'])(
      'holds the opening on the focused scrubber with %s even without a change event',
      (key) => {
        startPlayback(0);
        tick(99);
        const slider = screen.getByLabelText('Move scrubber');
        slider.focus();
        expect(fireEvent.keyDown(slider, { key })).toBe(true);
        tick(400);
        expect(slider).toHaveValue('0');
        expect(slider).toHaveFocus();
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
        play();
        tick(200);
        expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[1]]);
      }
    );

    it('ignores modified, composing, cancelled and unrelated scrubber keys during playback', () => {
      startPlayback(0);
      const slider = screen.getByLabelText('Move scrubber');
      slider.focus();
      for (const modifier of ['metaKey', 'altKey', 'ctrlKey', 'shiftKey', 'isComposing']) {
        expect(fireEvent.keyDown(slider, { key: 'Home', [modifier]: true })).toBe(true);
      }
      const cancelled = new KeyboardEvent('keydown', {
        key: 'Home',
        bubbles: true,
        cancelable: true,
      });
      cancelled.preventDefault();
      fireEvent(slider, cancelled);
      fireEvent.keyDown(slider, { key: 'Tab' });
      tick(100);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[1]]);
    });

    it.each(['touch', 'space'] as const)(
      'a %s press on Pause cannot become Play across the final tick',
      (input) => {
        startPlayback(9);
        const pause = screen.getByLabelText('Pause');
        pause.focus();
        if (input === 'touch') {
          fireEvent(pause, new MouseEvent('pointerdown', { bubbles: true, button: 0 }));
        } else {
          fireEvent.keyDown(pause, { key: ' ' });
        }
        tick(150);
        if (input === 'space') fireEvent.keyUp(pause, { key: ' ' });
        fireEvent.click(pause, { detail: input === 'touch' ? 1 : 0 });
        tick(400);
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
        expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
        expect(screen.getByLabelText('Play')).toHaveFocus();
        play();
        tick(200);
        expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[10]]);
      }
    );

    it('keeps a finished review paused on a cancelled press and accepts a fresh click', () => {
      startPlayback(9, true);
      const pause = screen.getByLabelText('Pause');
      fireEvent(pause, new MouseEvent('pointerdown', { bubbles: true, button: 0 }));
      fireEvent.pointerCancel(pause);
      tick(400);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      fireEvent.click(screen.getByLabelText('Play'), { detail: 1 });
      tick(200);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[10]]);
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
    });

    it('does not pause playback on a secondary press', () => {
      startPlayback(5);
      fireEvent(
        screen.getByLabelText('Pause'),
        new MouseEvent('pointerdown', { bubbles: true, button: 2 })
      );
      tick(100);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6]]);
    });

    it('pauses on grabbing the scrubber before a final tick can return to live play', () => {
      startPlayback(9);
      tick(99);
      const slider = screen.getByLabelText('Move scrubber');
      // The thumb is still on move 9. There is no change event until the drag moves.
      const press = new MouseEvent('pointerdown', { bubbles: true, cancelable: true, button: 0 });
      expect(fireEvent(slider, press)).toBe(true);
      tick(400);
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      expect(slider).toHaveValue('9');

      fireEvent.change(slider, { target: { value: '3' } });
      tick(400);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[3]]);
      play();
      tick(200);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[3], [4]]);
    });

    it.each(['touch', 'pen'])('stays paused after a %s press without dragging', (pointerType) => {
      startPlayback(9);
      const slider = screen.getByLabelText('Move scrubber');
      for (const type of ['pointerdown', 'pointerup']) {
        const event = new MouseEvent(type, { bubbles: true, cancelable: true, button: 0 });
        expect(fireEvent(slider, Object.assign(event, { pointerType }))).toBe(true);
      }
      tick(500);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
      play();
      tick(199);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      tick(1);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[10]]);
      expect(defaultProps.onExitHistoryView).toHaveBeenCalledTimes(1);
    });

    it('leaves playback running when the scrubber receives a secondary click', () => {
      startPlayback(5);
      fireEvent(
        screen.getByLabelText('Move scrubber'),
        new MouseEvent('pointerdown', { bubbles: true, button: 2 })
      );
      tick(100);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6]]);
    });

    it.each(['visible', 'isViewingHistory', 'hasSnapshots'] as const)(
      'stays paused after %s returns until Play is pressed',
      (key) => {
        const { rerender } = render(<HistoryPlaybackPanel {...defaultProps} />);
        play();
        tick(900);
        rerender(<HistoryPlaybackPanel {...defaultProps} {...{ [key]: false }} />);
        tick(1100);
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();

        rerender(<HistoryPlaybackPanel {...defaultProps} />);
        tick(1100);
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
        play();
        tick(1000);
        expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[6]]);
      }
    );

    it.each([0, NaN, Infinity])(
      'ignores shortcuts while the timeline has %s moves',
      (totalMoves) => {
        const { rerender } = render(<HistoryPlaybackPanel {...defaultProps} />);
        play();
        tick(900);
        rerender(<HistoryPlaybackPanel {...defaultProps} totalMoves={totalMoves} />);
        expect(screen.queryByLabelText('Move scrubber')).toBeNull();
        expect(fireEvent.keyDown(window, { key: 'Home' })).toBe(true);
        rerender(<HistoryPlaybackPanel {...defaultProps} />);
        tick(1200);
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
        expect(screen.getByLabelText('Play')).toBeEnabled();
      }
    );

    it('restarts at a changed speed and index, then stops on pause and unmount', () => {
      const { rerender, unmount } = render(<HistoryPlaybackPanel {...defaultProps} />);
      play();
      tick(900);
      fireEvent.click(screen.getByText('2x'));
      tick(300);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      rerender(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={1} />);
      tick(499);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      tick(1);
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[2]]);
      rerender(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={2} />);
      fireEvent.click(screen.getByLabelText('Pause'));
      tick(800);
      play();
      unmount();
      tick(800);
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledTimes(1);
    });
  });

  describe('auto-play', () => {
    it('starts playback when play button is clicked', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={0} />);

      fireEvent.click(screen.getByLabelText('Play'));

      // After clicking play, button should show pause
      expect(screen.getByLabelText('Pause')).toBeInTheDocument();
    });

    it('pauses playback when pause button is clicked', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={0} />);

      fireEvent.click(screen.getByLabelText('Play'));
      fireEvent.click(screen.getByLabelText('Pause'));

      expect(screen.getByLabelText('Play')).toBeInTheDocument();
    });

    it('advances moves at playback speed during autoplay', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={0} />);

      fireEvent.click(screen.getByLabelText('Play'));

      // At 1x speed, should advance every 1000ms
      act(() => {
        jest.advanceTimersByTime(1000);
      });

      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(1);
    });

    it('respects faster playback speed', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={0} />);

      // Set 2x speed
      fireEvent.click(screen.getByText('2x'));
      fireEvent.click(screen.getByLabelText('Play'));

      // At 2x speed, should advance every 500ms
      act(() => {
        jest.advanceTimersByTime(500);
      });

      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(1);
    });

    it('enters history view and starts from beginning when playing from non-history mode', () => {
      render(
        <HistoryPlaybackPanel {...defaultProps} isViewingHistory={false} currentMoveIndex={5} />
      );

      fireEvent.click(screen.getByLabelText('Play'));

      expect(defaultProps.onEnterHistoryView).toHaveBeenCalled();
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(0);
    });
  });

  describe('history shortcut ownership', () => {
    it.each(['select', 'slider', 'grid', 'listbox', 'combobox', 'textbox', 'editor'])(
      'leaves navigation to the %s while at the live board',
      (kind) => {
        const { getByTestId } = render(
          <>
            <HistoryPlaybackPanel {...defaultProps} isViewingHistory={false} />
            {kind === 'select' ? (
              <select data-testid="target">
                <option>Board size</option>
              </select>
            ) : kind === 'editor' ? (
              <div contentEditable suppressContentEditableWarning>
                <span data-testid="target">Notes</span>
              </div>
            ) : (
              <div role={kind} tabIndex={0} data-testid="target" />
            )}
          </>
        );
        const target = getByTestId('target');
        for (const key of ['ArrowLeft', 'ArrowRight', 'Home', 'End']) {
          expect(fireEvent.keyDown(target, { key })).toBe(true);
        }
        expect(defaultProps.onEnterHistoryView).not.toHaveBeenCalled();
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      }
    );

    it.each(['summary', 'nested button', 'custom button'])('preserves Space on %s', (name) => {
      const { getByTestId } = render(
        <>
          <HistoryPlaybackPanel {...defaultProps} />
          <details>
            <summary data-testid="summary">Advanced panels</summary>
          </details>
          <button>
            <span data-testid="nested button">Save</span>
          </button>
          <div role="button" tabIndex={0} data-testid="custom button">
            Options
          </div>
        </>
      );
      expect(fireEvent.keyDown(getByTestId(name), { key: ' ' })).toBe(true);
      expect(screen.getByLabelText('Play')).toBeEnabled();
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
    });

    it.each(['shiftKey', 'isComposing'])('does not seek on %s navigation', (modifier) => {
      render(<HistoryPlaybackPanel {...defaultProps} />);
      expect(fireEvent.keyDown(window, { key: 'ArrowLeft', [modifier]: true })).toBe(true);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
    });

    it('leaves Escape to an open native dialog', () => {
      render(
        <>
          <HistoryPlaybackPanel {...defaultProps} />
          <dialog open>Settings</dialog>
        </>
      );
      expect(fireEvent.keyDown(window, { key: 'Escape' })).toBe(true);
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
    });

    it.each(['ArrowLeft', 'ArrowRight', 'Home', 'End'])(
      'leaves %s with the board controls opened over a review',
      (key) => {
        const review = (
          <Dialog isOpen onClose={jest.fn()} ariaLabel="Game review">
            <button>Back to result</button>
            <HistoryPlaybackPanel {...defaultProps} reviewOnly />
          </Dialog>
        );
        const view = (help: boolean) => (
          <>
            {review}
            {help && <BoardControlsOverlay mode="sandbox" onClose={jest.fn()} />}
          </>
        );
        const { rerender } = render(view(false));
        const back = screen.getByText('Back to result');
        expect(back).toHaveFocus();
        rerender(view(true));
        const close = screen.getByRole('button', { name: 'Close board controls' });
        expect(close).toHaveFocus();
        expect(fireEvent.keyDown(close, { key })).toBe(true);
        expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();

        rerender(view(false));
        expect(back).toHaveFocus();
        expect(fireEvent.keyDown(back, { key })).toBe(false);
        expect(defaultProps.onMoveIndexChange).toHaveBeenCalledTimes(1);
      }
    );

    it('keeps the arrow keys after a click beside the buttons, but not under the controls', () => {
      const view = (help: boolean) => (
        <>
          <Dialog isOpen onClose={jest.fn()} ariaLabel="Game review">
            <button>Back to result</button>
            <HistoryPlaybackPanel {...defaultProps} reviewOnly />
          </Dialog>
          {help && <BoardControlsOverlay mode="sandbox" onClose={jest.fn()} />}
        </>
      );
      const { rerender } = render(view(false));
      // The board and the text take no focus, so a click there moves it to the page.
      screen.getByText('Back to result').blur();
      expect(document.body).toHaveFocus();
      expect(fireEvent.keyDown(document.body, { key: 'ArrowLeft' })).toBe(false);
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledTimes(1);

      rerender(view(true));
      screen.getByRole('button', { name: 'Close board controls' }).blur();
      expect(fireEvent.keyDown(document.body, { key: 'ArrowLeft' })).toBe(true);
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledTimes(1);
    });

    it.each([' ', 'Escape'])('does not play or exit through an inner dialog on %p', (key) => {
      const exit = jest.fn();
      const view = (choice: boolean) => (
        <Dialog isOpen onClose={exit} ariaLabel="Review">
          <HistoryPlaybackPanel {...defaultProps} reviewOnly />
          <Dialog isOpen={choice} onClose={jest.fn()} ariaLabel="Choice" closeOnEscape={false}>
            <h2 tabIndex={-1}>Choose a line</h2>
          </Dialog>
        </Dialog>
      );
      const { rerender } = render(view(false));
      rerender(view(true));
      const heading = screen.getByText('Choose a line');
      heading.focus();
      expect(fireEvent.keyDown(heading, { key })).toBe(true);
      expect(exit).not.toHaveBeenCalled();
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
      expect(screen.getByLabelText('Play')).toBeEnabled();
    });

    it('retains timeline shortcuts inside a review dialog, outside the focused controls', () => {
      render(
        <div role="dialog" aria-modal="true">
          <h2 tabIndex={-1}>Review</h2>
          <HistoryPlaybackPanel {...defaultProps} reviewOnly />
        </div>
      );
      const title = screen.getByText('Review');
      for (const key of ['ArrowLeft', 'ArrowRight', 'Home', 'End', ' ']) {
        expect(fireEvent.keyDown(title, { key })).toBe(false);
      }
      expect(defaultProps.onMoveIndexChange.mock.calls).toEqual([[4], [6], [0], [10]]);
      expect(screen.getByLabelText('Pause')).toBeEnabled();
      expect(fireEvent.keyDown(screen.getByLabelText('Move scrubber'), { key: 'Home' })).toBe(true);
      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledTimes(4);
      expect(fireEvent.keyDown(title, { key: 'Escape' })).toBe(false);
      expect(defaultProps.onExitHistoryView).toHaveBeenCalledTimes(1);
    });
  });

  describe('keyboard shortcuts', () => {
    it('ArrowLeft triggers step back', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={5} />);

      fireEvent.keyDown(window, { key: 'ArrowLeft' });

      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(4);
    });

    it('ArrowRight triggers step forward', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={5} totalMoves={10} />);

      fireEvent.keyDown(window, { key: 'ArrowRight' });

      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(6);
    });

    it('Space toggles play/pause', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={0} />);

      fireEvent.keyDown(window, { key: ' ' });

      expect(screen.getByLabelText('Pause')).toBeInTheDocument();
    });

    it('Home jumps to start', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={5} />);

      fireEvent.keyDown(window, { key: 'Home' });

      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(0);
    });

    it('End jumps to end', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={5} totalMoves={10} />);

      fireEvent.keyDown(window, { key: 'End' });

      expect(defaultProps.onMoveIndexChange).toHaveBeenCalledWith(10);
    });

    it('keeps history open on an Escape repeat from another control', () => {
      render(<HistoryPlaybackPanel {...defaultProps} />);
      fireEvent.keyDown(window, { key: 'Escape', repeat: true });
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
    });

    it('accepts a fresh Escape only from its own scrubber among focused ranges', () => {
      render(
        <>
          <HistoryPlaybackPanel {...defaultProps} />
          <input type="range" aria-label="Volume" />
        </>
      );
      const volume = screen.getByLabelText('Volume');
      volume.focus();
      expect(fireEvent.keyDown(volume, { key: 'Escape' })).toBe(true);
      const scrubber = screen.getByLabelText('Move scrubber');
      scrubber.focus();
      expect(fireEvent.keyDown(scrubber, { key: 'End' })).toBe(true);
      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
      expect(fireEvent.keyDown(scrubber, { key: 'Escape', altKey: true })).toBe(true);
      fireEvent.keyDown(scrubber, { key: 'Escape', repeat: true });
      expect(defaultProps.onExitHistoryView).not.toHaveBeenCalled();
      expect(fireEvent.keyDown(scrubber, { key: 'Escape' })).toBe(false);
      expect(defaultProps.onExitHistoryView).toHaveBeenCalledTimes(1);
    });

    it('Escape exits history view', () => {
      render(<HistoryPlaybackPanel {...defaultProps} />);

      fireEvent.keyDown(window, { key: 'Escape' });

      expect(defaultProps.onExitHistoryView).toHaveBeenCalled();
    });

    it('ignores keyboard shortcuts when target is input', () => {
      render(<HistoryPlaybackPanel {...defaultProps} currentMoveIndex={5} />);

      // Create an input element and dispatch keydown from it
      const inputElement = document.createElement('input');
      document.body.appendChild(inputElement);

      fireEvent.keyDown(inputElement, { key: 'ArrowLeft' });

      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();

      document.body.removeChild(inputElement);
    });

    it('does not respond to shortcuts when not visible', () => {
      render(<HistoryPlaybackPanel {...defaultProps} visible={false} currentMoveIndex={5} />);

      fireEvent.keyDown(window, { key: 'ArrowLeft' });

      expect(defaultProps.onMoveIndexChange).not.toHaveBeenCalled();
    });
  });

  describe('hasSnapshots=false', () => {
    it('shows unavailable message when hasSnapshots is false', () => {
      render(<HistoryPlaybackPanel {...defaultProps} hasSnapshots={false} />);

      expect(screen.getByText(/Earlier board positions are unavailable/)).toBeInTheDocument();
    });

    it('cannot change speed until a board can be played back', () => {
      const { rerender } = render(<HistoryPlaybackPanel {...defaultProps} hasSnapshots={false} />);
      const fast = screen.getByRole('button', { name: '5x' });
      expect(fast).toBeDisabled();
      fireEvent.click(fast);
      expect(fast).toHaveAttribute('aria-pressed', 'false');
      rerender(<HistoryPlaybackPanel {...defaultProps} hasSnapshots />);
      expect(fast).toBeEnabled();
      fireEvent.click(fast);
      expect(fast).toHaveAttribute('aria-pressed', 'true');
    });

    it('disables controls when hasSnapshots is false', () => {
      render(<HistoryPlaybackPanel {...defaultProps} hasSnapshots={false} />);

      expect(screen.getByLabelText('Step back')).toBeDisabled();
      expect(screen.getByLabelText('Step forward')).toBeDisabled();
      expect(screen.getByLabelText('Jump to start')).toBeDisabled();
      expect(screen.getByLabelText('Jump to end')).toBeDisabled();
      expect(screen.getByLabelText('Move scrubber')).toBeDisabled();
    });

    it('hides Back to the game button when hasSnapshots is false', () => {
      render(<HistoryPlaybackPanel {...defaultProps} hasSnapshots={false} />);

      expect(screen.queryByText('Back to the game')).not.toBeInTheDocument();
    });
  });

  it('names the key for each step button', () => {
    render(<HistoryPlaybackPanel {...defaultProps} />);

    expect(screen.getByLabelText('Step back')).toHaveAttribute('title', 'Step back (←)');
    expect(screen.getByLabelText('Step forward')).toHaveAttribute('title', 'Step forward (→)');
  });
});
