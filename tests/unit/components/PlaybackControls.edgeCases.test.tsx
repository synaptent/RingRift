import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import { PlaybackControls } from '../../../src/client/components/ReplayPanel/PlaybackControls';

const baseProps = {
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

describe('PlaybackControls edge cases', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  it.each([
    [20, true],
    [0, false],
    [-1, false],
    [NaN, false],
  ] as const)('disables seeking for %s moves when loading is %s', (totalMoves, isLoading) => {
    render(
      <PlaybackControls {...baseProps} isPlaying totalMoves={totalMoves} isLoading={isLoading} />
    );
    const position = screen.getByRole('slider', { name: 'Playback position' });
    expect(position).toBeDisabled();
    fireEvent(position, new MouseEvent('pointerdown', { bubbles: true, button: 0 }));
    fireEvent.change(position, { target: { value: '3' } });
    expect(baseProps.onJumpToMove).not.toHaveBeenCalled();
    expect(baseProps.onTogglePlay).not.toHaveBeenCalled();
  });

  it('does not compute a move from a synthetic click on a zero-width slider', () => {
    render(<PlaybackControls {...baseProps} />);
    const position = screen.getByRole('slider', { name: 'Playback position' });
    expect(position.getBoundingClientRect().width).toBe(0);
    fireEvent.click(position, { clientX: 0 });
    expect(baseProps.onJumpToMove).not.toHaveBeenCalled();
  });

  it('disables Play button when isLoading is true even if canStepForward is true', () => {
    render(<PlaybackControls {...baseProps} isLoading={true} canStepForward={true} />);
    expect(screen.getByRole('button', { name: /Play/i })).toBeDisabled();
  });

  it.each([
    [99, 20],
    [-5, 0],
    [NaN, 0],
  ])('shows move %s as %i on the slider and in its label', (currentMove, expected) => {
    render(<PlaybackControls {...baseProps} currentMove={currentMove} totalMoves={20} />);
    const position = screen.getByRole('slider', { name: 'Playback position' });
    expect(position).toHaveValue(String(expected));
    expect(position).toHaveAttribute('aria-valuetext', `Move ${expected} of 20`);
  });
});
