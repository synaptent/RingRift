import { act, fireEvent, render } from '@testing-library/react';
import { BoardView } from '../../../src/client/components/BoardView';
import { useBackendBoardHandlers } from '../../../src/client/hooks/useBackendBoardHandlers';
import { useBackendBoardSelection } from '../../../src/client/hooks/useBackendBoardSelection';
import type { Move } from '../../../src/shared/types/game';
import { addStack, createTestGameState } from '../../utils/fixtures';

it.each(['Enter', ' '])('holding %j on your stack cannot confirm a ring placement', (key) => {
  const game = createTestGameState({ currentPlayer: 1 });
  const to = { x: 2, y: 2 };
  addStack(game.board, to, 1);
  const validMoves: Move[] = [
    {
      type: 'place_ring',
      id: 'one',
      placementCount: 1,
      placedOnStack: true,
      player: 1,
      to,
      moveNumber: 1,
      timestamp: new Date(0),
      thinkTime: 0,
    },
  ];
  const submitMove = jest.fn();
  function Host() {
    const selection = useBackendBoardSelection(game, validMoves);
    const { handleCellClick } = useBackendBoardHandlers({
      ...selection,
      gameState: game,
      validMoves,
      submitMove,
      submitMoveById: jest.fn(),
      isPlayer: true,
      isConnectionActive: true,
      isMyTurn: true,
      triggerInvalidMove: jest.fn(),
    });
    return (
      <BoardView
        boardType={game.boardType}
        board={game.board}
        selectedPosition={selection.selected}
        validTargets={selection.validTargets}
        onCellClick={(cell) => handleCellClick(cell, game.board)}
      />
    );
  }
  const { container } = render(<Host />);
  const cell = container.querySelector<HTMLElement>('[data-x="2"][data-y="2"]');
  if (!cell) throw new Error('Missing stack');
  act(() => cell.focus());
  fireEvent.keyDown(cell, { key });
  expect(submitMove).not.toHaveBeenCalled();
  // Repeats still need preventDefault so the button cannot activate natively.
  expect(fireEvent.keyDown(cell, { key, repeat: true })).toBe(false);
  expect(submitMove).not.toHaveBeenCalled();
  fireEvent.keyUp(cell, { key });
  fireEvent.keyDown(cell, { key });
  expect(submitMove).toHaveBeenCalledTimes(1);
  expect(submitMove).toHaveBeenCalledWith(expect.objectContaining({ type: 'place_ring', to }));
});

it('continues arrow navigation while a key is held on the small hex board', () => {
  const game = createTestGameState({ boardType: 'hex8' });
  const click = jest.fn();
  const { container } = render(
    <BoardView boardType="hex8" board={game.board} onCellClick={click} />
  );
  const center = container.querySelector<HTMLElement>('[data-x="0"][data-y="0"]');
  if (!center) throw new Error('Missing centre');
  act(() => center.focus());
  fireEvent.keyDown(center, { key: 'ArrowRight', repeat: true });
  expect(document.activeElement).not.toBe(center);
  expect(click).not.toHaveBeenCalled();
});
