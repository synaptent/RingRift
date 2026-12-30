import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { MoveInfo } from '../../../src/client/components/ReplayPanel/MoveInfo';
import type { ReplayMoveRecord } from '../../../src/client/types/replay';

function card(moveType: string, leaves?: string) {
  const move: ReplayMoveRecord = {
    moveNumber: 7,
    turnNumber: 2,
    player: 2,
    moveType,
    phase: 'movement',
    move: { from: { x: 1, y: 0 }, to: { x: 4, y: 0 }, leaves },
    timestamp: null,
    thinkTimeMs: 50,
  };
  return <MoveInfo move={move} moveNumber={7} notationOptions={{ boardType: 'square8' }} />;
}

it.each(['move_stack', 'overtaking_capture', 'continue_capture_segment'])(
  'distinguishes which ring stayed behind on the same %s path',
  (type) => {
    const view = render(card(type, 'top'));
    expect(screen.getByText('Left the top ring behind')).toBeVisible();
    view.rerender(card(type, 'bottom'));
    expect(screen.getByText('Left the bottom ring behind')).toBeVisible();
    expect(screen.getByText('50ms')).toBeVisible();
    view.rerender(card(type));
    expect(screen.queryByText(/ring behind/)).toBeNull();
  }
);

it('does not claim a ring was left on a placement or an unknown choice', () => {
  const view = render(card('place_ring', 'top'));
  expect(screen.queryByText(/ring behind/)).toBeNull();
  view.rerender(card('move_stack', 'middle'));
  expect(screen.queryByText(/ring behind/)).toBeNull();
});
