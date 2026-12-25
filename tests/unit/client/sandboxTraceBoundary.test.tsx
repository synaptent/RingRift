import { render, screen } from '@testing-library/react';
import { SandboxBoardSection } from '../../../src/client/components/sandbox/SandboxBoardSection';
import { toBoardViewModel } from '../../../src/client/adapters/gameViewModels';
import { addStack, createTestBoard } from '../../utils/fixtures';

describe.each(['square8', 'hex8'] as const)('%s last move during review', (shape) => {
  const noop = () => {};
  function panel(review: boolean, moving = false, history = false) {
    // Both games have a stack on the same cell, reached from different directions.
    const to = shape === 'square8' ? { x: 3, y: 1 } : { x: 1, y: 0, z: -1 };
    const from = shape === 'square8' ? { x: 1, y: 1 } : { x: -1, y: 0, z: 1 };
    const recordedFrom = shape === 'square8' ? { x: 3, y: 3 } : { x: 1, y: -2, z: 1 };
    const board = createTestBoard(shape);
    const playerNumber = review ? 2 : 1;
    addStack(board, to, playerNumber);
    const animation = {
      id: review ? 'recorded' : 'live',
      type: 'move' as const,
      from: review ? recordedFrom : from,
      to,
      playerNumber,
      settled: true,
    };
    return (
      <SandboxBoardSection
        selectedPosition={undefined}
        validTargets={[]}
        boardState={board}
        boardViewModel={toBoardViewModel(board)}
        isInReplayMode={review}
        isViewingHistory={history}
        pendingAnimation={!review && moving ? animation : null}
        replayAnimation={review && moving ? animation : null}
        chainCapturePath={undefined}
        shakingCellKey={null}
        overlays={{
          showMovementGrid: false,
          showLineOverlays: false,
          showTerritoryOverlays: false,
        }}
        onCellClick={noop}
        onCellDoubleClick={noop}
        onCellContextMenu={noop}
        onAnimationComplete={noop}
        onReplayAnimationComplete={noop}
        onShowBoardControls={noop}
      />
    );
  }

  it.each([true, false])('keeps the trace only on its own board (review first: %s)', (review) => {
    const view = render(panel(review, true));
    view.rerender(panel(review));
    expect(screen.getByTestId('last-move-trace')).toBeInTheDocument();
    const mounted = screen.getByTestId('board-view');
    view.rerender(panel(!review));
    expect(screen.getByTestId('board-view')).toBe(mounted);
    expect(screen.queryByTestId('last-move-trace')).toBeNull();
  });

  it('leaves the replay arrow off the history slider', () => {
    const view = render(panel(true, true));
    view.rerender(panel(true));
    expect(screen.getByTestId('last-move-trace')).toBeInTheDocument();
    view.rerender(panel(true, false, true));
    expect(screen.queryByTestId('last-move-trace')).toBeNull();
  });

  it('restores the live arrow after a replay and starts the next review without an arrow', () => {
    const path = () =>
      screen.getByTestId('last-move-trace').querySelector('polyline')?.getAttribute('points');
    const view = render(panel(false, true));
    view.rerender(panel(false));
    const live = path();
    expect(live).toBeTruthy();
    view.rerender(panel(true, true));
    view.rerender(panel(true));
    expect(path()).toBeTruthy();
    expect(path()).not.toBe(live);
    view.rerender(panel(false));
    expect(path()).toBe(live);
    view.rerender(panel(true));
    expect(screen.queryByTestId('last-move-trace')).toBeNull();
  });
});
