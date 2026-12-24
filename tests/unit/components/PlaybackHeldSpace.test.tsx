import { fireEvent, render, screen } from '@testing-library/react';
import { HistoryPlaybackPanel } from '../../../src/client/components/HistoryPlaybackPanel';

describe.each([false, true])('timeline keyboard shortcuts with reviewOnly=%s', (reviewOnly) => {
  function setup() {
    const seek = jest.fn();
    render(
      <HistoryPlaybackPanel
        totalMoves={10}
        currentMoveIndex={4}
        isViewingHistory
        reviewOnly={reviewOnly}
        onMoveIndexChange={seek}
        onEnterHistoryView={jest.fn()}
        onExitHistoryView={jest.fn()}
      />
    );
    return seek;
  }

  it('toggles once per Space press and prevents scrolling throughout the hold', () => {
    setup();
    for (const label of ['Pause', 'Play']) {
      expect(fireEvent.keyDown(window, { key: ' ' })).toBe(false);
      expect(screen.getByLabelText(label)).toBeTruthy();
      expect(fireEvent.keyDown(window, { key: ' ', repeat: true })).toBe(false);
      expect(screen.getByLabelText(label)).toBeTruthy();
      fireEvent.keyUp(window, { key: ' ' });
    }
  });

  it('still lets held arrows seek and leaves native button activation alone', () => {
    const seek = setup();
    expect(fireEvent.keyDown(window, { key: 'ArrowRight', repeat: true })).toBe(false);
    expect(seek).toHaveBeenCalledWith(5);
    const play = screen.getByLabelText('Play');
    expect(fireEvent.keyDown(play, { key: ' ', repeat: true })).toBe(true);
    expect(screen.getByLabelText('Play')).toBe(play);
  });
});
