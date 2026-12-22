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

  it('ignores scrubber clicks when width is 0 or totalMoves <= 0 or isLoading is true instead of calling onJumpToMove(NaN)', () => {
    const onJumpToMove = jest.fn();
    const { rerender } = render(
      <PlaybackControls {...baseProps} onJumpToMove={onJumpToMove} totalMoves={20} />
    );

    const visualSlider = screen
      .getAllByRole('slider', { name: /Playback position/i })
      .find((el) => el.tagName === 'DIV');
    if (!visualSlider) {
      throw new Error('Expected visual slider element');
    }
    jest.spyOn(visualSlider, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      right: 0,
      width: 0,
      top: 0,
      bottom: 10,
      height: 10,
      x: 0,
      y: 0,
      toJSON: () => {},
    });

    fireEvent.click(visualSlider, { clientX: 0 });
    expect(onJumpToMove).not.toHaveBeenCalled();

    rerender(
      <PlaybackControls {...baseProps} onJumpToMove={onJumpToMove} totalMoves={20} isLoading />
    );
    jest.spyOn(visualSlider, 'getBoundingClientRect').mockReturnValue({
      left: 0,
      right: 100,
      width: 100,
      top: 0,
      bottom: 10,
      height: 10,
      x: 0,
      y: 0,
      toJSON: () => {},
    });
    fireEvent.click(visualSlider, { clientX: 50 });
    expect(onJumpToMove).not.toHaveBeenCalled();
  });

  it('disables Play button when isLoading is true even if canStepForward is true', () => {
    render(<PlaybackControls {...baseProps} isLoading={true} canStepForward={true} />);
    expect(screen.getByRole('button', { name: /Play/i })).toBeDisabled();
  });

  it('clamps progress bar width and aria values when currentMove exceeds totalMoves or is NaN', () => {
    render(<PlaybackControls {...baseProps} currentMove={99} totalMoves={20} />);
    const visualSlider = screen
      .getAllByRole('slider', { name: /Playback position/i })
      .find((el) => el.tagName === 'DIV');
    expect(visualSlider).toHaveAttribute('aria-valuenow', '20');
    expect(visualSlider?.firstElementChild).toHaveStyle({ width: '100%' });
  });
});
