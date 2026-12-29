import { render, screen, fireEvent } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { PlaybackControls } from '../../../src/client/components/ReplayPanel/PlaybackControls';

describe('PlaybackControls', () => {
  const defaultProps = {
    currentMove: 5,
    totalMoves: 20,
    isPlaying: false,
    playbackSpeed: 1 as const,
    canStepForward: true,
    canStepBackward: true,
    onStepForward: jest.fn(),
    onStepBackward: jest.fn(),
    onJumpToStart: jest.fn(),
    onJumpToEnd: jest.fn(),
    onJumpToMove: jest.fn(),
    onTogglePlay: jest.fn(),
    onSetSpeed: jest.fn(),
  };

  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('transport buttons rendering', () => {
    it('renders jump to start button', () => {
      render(<PlaybackControls {...defaultProps} />);

      expect(screen.getByRole('button', { name: /Jump to start/i })).toBeInTheDocument();
    });

    it('renders step backward button', () => {
      render(<PlaybackControls {...defaultProps} />);

      expect(screen.getByRole('button', { name: /Step backward/i })).toBeInTheDocument();
    });

    it('renders play button when not playing', () => {
      render(<PlaybackControls {...defaultProps} isPlaying={false} />);

      expect(screen.getByRole('button', { name: /Play/i })).toBeInTheDocument();
    });

    it('renders pause button when playing', () => {
      render(<PlaybackControls {...defaultProps} isPlaying={true} />);

      expect(screen.getByRole('button', { name: /Pause/i })).toBeInTheDocument();
    });

    it('renders step forward button', () => {
      render(<PlaybackControls {...defaultProps} />);

      expect(screen.getByRole('button', { name: /Step forward/i })).toBeInTheDocument();
    });

    it('renders jump to end button', () => {
      render(<PlaybackControls {...defaultProps} />);

      expect(screen.getByRole('button', { name: /Jump to end/i })).toBeInTheDocument();
    });
  });

  describe('transport button interactions', () => {
    it('calls onJumpToStart when jump to start button is clicked', async () => {
      const onJumpToStart = jest.fn();
      const user = userEvent.setup();
      render(<PlaybackControls {...defaultProps} onJumpToStart={onJumpToStart} />);

      await user.click(screen.getByRole('button', { name: /Jump to start/i }));

      expect(onJumpToStart).toHaveBeenCalledTimes(1);
    });

    it('calls onStepBackward when step backward button is clicked', async () => {
      const onStepBackward = jest.fn();
      const user = userEvent.setup();
      render(<PlaybackControls {...defaultProps} onStepBackward={onStepBackward} />);

      await user.click(screen.getByRole('button', { name: /Step backward/i }));

      expect(onStepBackward).toHaveBeenCalledTimes(1);
    });

    it('calls onTogglePlay when play button is clicked', async () => {
      const onTogglePlay = jest.fn();
      const user = userEvent.setup();
      render(<PlaybackControls {...defaultProps} onTogglePlay={onTogglePlay} />);

      await user.click(screen.getByRole('button', { name: /Play/i }));

      expect(onTogglePlay).toHaveBeenCalledTimes(1);
    });

    it('calls onTogglePlay when pause button is clicked', async () => {
      const onTogglePlay = jest.fn();
      const user = userEvent.setup();
      render(<PlaybackControls {...defaultProps} isPlaying={true} onTogglePlay={onTogglePlay} />);

      await user.click(screen.getByRole('button', { name: /Pause/i }));

      expect(onTogglePlay).toHaveBeenCalledTimes(1);
    });

    it('ignores held Enter on Play and Pause but lets single-step controls repeat', async () => {
      const user = userEvent.setup();
      const { rerender } = render(<PlaybackControls {...defaultProps} />);
      const play = screen.getByRole('button', { name: 'Play' });
      play.focus();
      await user.keyboard('{Enter}');
      rerender(<PlaybackControls {...defaultProps} isPlaying />);
      const repeat = { key: 'Enter', repeat: true };
      const pause = screen.getByRole('button', { name: 'Pause' });
      expect(pause).toHaveFocus();
      expect(fireEvent.keyDown(pause, repeat)).toBe(false);
      expect(defaultProps.onTogglePlay).toHaveBeenCalledTimes(1);
      await user.keyboard('[Space]');
      expect(defaultProps.onTogglePlay).toHaveBeenCalledTimes(2);
      rerender(<PlaybackControls {...defaultProps} />);
      expect(fireEvent.keyDown(play, repeat)).toBe(false);
      expect(fireEvent.keyDown(screen.getByLabelText('Step forward'), repeat)).toBe(true);
    });

    it('calls onStepForward when step forward button is clicked', async () => {
      const onStepForward = jest.fn();
      const user = userEvent.setup();
      render(<PlaybackControls {...defaultProps} onStepForward={onStepForward} />);

      await user.click(screen.getByRole('button', { name: /Step forward/i }));

      expect(onStepForward).toHaveBeenCalledTimes(1);
    });

    it('calls onJumpToEnd when jump to end button is clicked', async () => {
      const onJumpToEnd = jest.fn();
      const user = userEvent.setup();
      render(<PlaybackControls {...defaultProps} onJumpToEnd={onJumpToEnd} />);

      await user.click(screen.getByRole('button', { name: /Jump to end/i }));

      expect(onJumpToEnd).toHaveBeenCalledTimes(1);
    });
  });

  describe('disabled states', () => {
    it('disables backward buttons when canStepBackward is false', () => {
      render(<PlaybackControls {...defaultProps} canStepBackward={false} />);

      expect(screen.getByRole('button', { name: /Jump to start/i })).toBeDisabled();
      expect(screen.getByRole('button', { name: /Step backward/i })).toBeDisabled();
    });

    it('disables forward buttons when canStepForward is false', () => {
      render(<PlaybackControls {...defaultProps} canStepForward={false} />);

      expect(screen.getByRole('button', { name: /Step forward/i })).toBeDisabled();
      expect(screen.getByRole('button', { name: /Jump to end/i })).toBeDisabled();
    });

    it('disables play button when canStepForward is false and not playing', () => {
      render(<PlaybackControls {...defaultProps} canStepForward={false} isPlaying={false} />);

      expect(screen.getByRole('button', { name: /Play/i })).toBeDisabled();
    });

    it('does not disable pause button when playing even if canStepForward is false', () => {
      render(<PlaybackControls {...defaultProps} canStepForward={false} isPlaying={true} />);

      expect(screen.getByRole('button', { name: /Pause/i })).not.toBeDisabled();
    });

    it('disables all transport buttons when isLoading is true', () => {
      render(<PlaybackControls {...defaultProps} isLoading={true} />);

      expect(screen.getByRole('button', { name: /Jump to start/i })).toBeDisabled();
      expect(screen.getByRole('button', { name: /Step backward/i })).toBeDisabled();
      expect(screen.getByRole('button', { name: /Step forward/i })).toBeDisabled();
      expect(screen.getByRole('button', { name: /Jump to end/i })).toBeDisabled();
    });
  });

  describe('speed selector', () => {
    it('renders all speed options', () => {
      render(<PlaybackControls {...defaultProps} />);

      expect(screen.getByRole('button', { name: /0\.5x/i })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /1x/i })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /2x/i })).toBeInTheDocument();
      expect(screen.getByRole('button', { name: /4x/i })).toBeInTheDocument();
    });

    it('shows Speed label', () => {
      render(<PlaybackControls {...defaultProps} />);

      expect(screen.getByText('Speed:')).toBeInTheDocument();
    });

    it('calls onSetSpeed when speed button is clicked', async () => {
      const onSetSpeed = jest.fn();
      const user = userEvent.setup();
      render(<PlaybackControls {...defaultProps} onSetSpeed={onSetSpeed} />);

      await user.click(screen.getByRole('button', { name: /2x/i }));

      expect(onSetSpeed).toHaveBeenCalledWith(2);
    });

    it('calls onSetSpeed with 0.5 when slow speed is clicked', async () => {
      const onSetSpeed = jest.fn();
      const user = userEvent.setup();
      render(<PlaybackControls {...defaultProps} onSetSpeed={onSetSpeed} />);

      await user.click(screen.getByRole('button', { name: /0\.5x/i }));

      expect(onSetSpeed).toHaveBeenCalledWith(0.5);
    });

    it('highlights currently selected speed', () => {
      render(<PlaybackControls {...defaultProps} playbackSpeed={2} />);

      const speed2Button = screen.getByRole('button', { name: /2x/i });
      expect(speed2Button).toHaveClass('border-emerald-500/50');
      expect(speed2Button).toHaveClass('bg-emerald-900/40');
    });
  });

  describe('progress bar / scrubber', () => {
    it('exposes one playback position that a keyboard user can reach and change', async () => {
      const user = userEvent.setup();
      render(<PlaybackControls {...defaultProps} />);

      const position = screen.getByRole('slider', { name: 'Playback position' });
      screen.getByRole('button', { name: '4x' }).focus();
      await user.tab();
      expect(position).toHaveFocus();
      expect(position).toHaveAttribute('aria-valuetext', 'Move 5 of 20');
      fireEvent.change(position, { target: { value: '6' } });
      expect(defaultProps.onJumpToMove).toHaveBeenCalledTimes(1);
      expect(defaultProps.onJumpToMove).toHaveBeenCalledWith(6);
    });

    it('offers the visible native scrubber for both dragging and keyboard use', () => {
      render(<PlaybackControls {...defaultProps} />);
      const position = screen.getByRole('slider', { name: 'Playback position' });
      expect(position).not.toHaveClass('sr-only');
      expect(position).toHaveAttribute('type', 'range');
      expect(position).toHaveAttribute('min', '0');
      expect(position).toHaveAttribute('max', '20');
      expect(position).toHaveValue('5');
      fireEvent.input(position, { target: { value: '10' } });
      expect(defaultProps.onJumpToMove.mock.calls).toEqual([[10]]);
    });

    it('pauses before the first drag update without seeking or blocking the native action', () => {
      render(<PlaybackControls {...defaultProps} isPlaying />);
      const position = screen.getByRole('slider', { name: 'Playback position' });
      const press = new MouseEvent('pointerdown', { bubbles: true, cancelable: true, button: 0 });
      expect(fireEvent(position, press)).toBe(true);
      expect(defaultProps.onTogglePlay).toHaveBeenCalledTimes(1);
      expect(defaultProps.onJumpToMove).not.toHaveBeenCalled();
    });

    it('does not start a paused replay or pause on a secondary click', () => {
      const { rerender } = render(<PlaybackControls {...defaultProps} />);
      const position = screen.getByRole('slider', { name: 'Playback position' });
      fireEvent(position, new MouseEvent('pointerdown', { bubbles: true, button: 0 }));
      rerender(<PlaybackControls {...defaultProps} isPlaying />);
      fireEvent(position, new MouseEvent('pointerdown', { bubbles: true, button: 2 }));
      expect(defaultProps.onTogglePlay).not.toHaveBeenCalled();
      expect(defaultProps.onJumpToMove).not.toHaveBeenCalled();
    });

    it('also pauses for a keyboard seek with no pointer press', () => {
      render(<PlaybackControls {...defaultProps} isPlaying />);
      const position = screen.getByRole('slider', { name: 'Playback position' });
      fireEvent.change(position, { target: { value: '15' } });
      expect(defaultProps.onTogglePlay).toHaveBeenCalledTimes(1);
      expect(defaultProps.onJumpToMove.mock.calls).toEqual([[15]]);
    });

    it.each([
      [-1, 0],
      [150, 20],
    ])('bounds a seek to %i at move %i', (requested, expected) => {
      render(<PlaybackControls {...defaultProps} />);
      const position = screen.getByRole('slider', { name: 'Playback position' });
      fireEvent.change(position, { target: { value: String(requested) } });
      expect(defaultProps.onJumpToMove.mock.calls).toEqual([[expected]]);
    });
  });

  describe('move counter', () => {
    it('displays current move', () => {
      render(<PlaybackControls {...defaultProps} currentMove={7} />);

      expect(screen.getByText('Move 7')).toBeInTheDocument();
    });

    it('displays total moves', () => {
      render(<PlaybackControls {...defaultProps} totalMoves={25} />);

      expect(screen.getByText('of 25')).toBeInTheDocument();
    });

    it('updates when current move changes', () => {
      const { rerender } = render(<PlaybackControls {...defaultProps} currentMove={3} />);

      expect(screen.getByText('Move 3')).toBeInTheDocument();

      rerender(<PlaybackControls {...defaultProps} currentMove={10} />);

      expect(screen.getByText('Move 10')).toBeInTheDocument();
    });
  });

  describe('progress calculation', () => {
    it.each([0, 20])('shows move %i at the correct end of the track', (move) => {
      render(<PlaybackControls {...defaultProps} currentMove={move} totalMoves={20} />);
      const position = screen.getByRole('slider');
      expect(position).toHaveValue(String(move));
      expect(position).toHaveAttribute('aria-valuetext', `Move ${move} of 20`);
    });

    it('handles totalMoves of 0 without error', () => {
      // Should not throw an error (division by zero)
      render(<PlaybackControls {...defaultProps} currentMove={0} totalMoves={0} />);

      expect(screen.getByText('Move 0')).toBeInTheDocument();
      expect(screen.getByText('of 0')).toBeInTheDocument();
    });
  });

  describe('play button styling', () => {
    it('applies playing state styling when isPlaying is true', () => {
      render(<PlaybackControls {...defaultProps} isPlaying={true} />);

      const pauseButton = screen.getByRole('button', { name: /Pause/i });
      expect(pauseButton).toHaveClass('bg-emerald-900/40');
      expect(pauseButton).toHaveClass('border-emerald-500/50');
    });

    it('does not apply playing state styling when isPlaying is false', () => {
      render(<PlaybackControls {...defaultProps} isPlaying={false} />);

      const playButton = screen.getByRole('button', { name: /Play/i });
      expect(playButton).not.toHaveClass('bg-emerald-900/40');
    });
  });

  describe('custom className', () => {
    it('applies custom className to container', () => {
      const { container } = render(<PlaybackControls {...defaultProps} className="custom-class" />);

      expect(container.firstChild).toHaveClass('custom-class');
    });
  });
});
