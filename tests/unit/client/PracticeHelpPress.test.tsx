import { useState } from 'react';
import { fireEvent, render, screen } from '@testing-library/react';
import { BoardControlsOverlay } from '../../../src/client/components/BoardControlsOverlay';
import { TeachingOverlay } from '../../../src/client/components/TeachingOverlay';
import { useRematchPress } from '../../../src/client/hooks/useRematchPress';

function practice(lesson: boolean) {
  const play = jest.fn();

  function Table() {
    const [open, setOpen] = useState(true);
    const { guard, guardDismiss } = useRematchPress(() => {}, true);
    const close = guardDismiss(() => setOpen(false));
    return (
      <>
        <main {...guard}>
          <button onClick={play}>Place</button>
        </main>
        {open &&
          (lesson ? (
            <TeachingOverlay
              topic="ring_placement"
              position="bottom-right"
              isOpen
              onClose={close}
            />
          ) : (
            <BoardControlsOverlay mode="sandbox" onClose={close} />
          ))}
      </>
    );
  }

  render(<Table />);
  return play;
}

function tap(target: Element, time: number, x = 325) {
  for (const type of ['pointerdown', 'click']) {
    const event = new MouseEvent(type, { bubbles: true, detail: 1, clientX: x, clientY: 206 });
    Object.defineProperty(event, 'timeStamp', { value: time });
    fireEvent(target, event);
  }
}

it.each(['lesson', 'controls', 'backdrop'])('protects a cell exposed by closing %s', (kind) => {
  const play = practice(kind === 'lesson');
  const close =
    kind === 'lesson'
      ? screen.getByLabelText('Close')
      : screen.getByTestId(
          kind === 'controls' ? 'board-controls-close-button' : 'board-controls-overlay'
        );
  tap(close, 1000, 319);
  expect(close.isConnected).toBe(false);
  const cell = screen.getByText('Place');
  tap(cell, 1076);
  expect(play).not.toHaveBeenCalled();
  tap(cell, 1420);
  expect(play).toHaveBeenCalledTimes(1);
});

it('allows a fresh tap on the same cell after the double-tap interval', () => {
  const play = practice(true);
  tap(screen.getByLabelText('Close'), 1000);
  tap(screen.getByText('Place'), 1300);
  expect(play).toHaveBeenCalledTimes(1);
});

it('allows a quick move on a different cell', () => {
  const play = practice(true);
  tap(screen.getByLabelText('Close'), 1000);
  tap(screen.getByText('Place'), 1076, 285);
  expect(play).toHaveBeenCalledTimes(1);
});

it('lets a keyboard user play immediately after Escape', () => {
  const play = practice(false);
  fireEvent.keyDown(document, { key: 'Escape' });
  expect(screen.queryByTestId('board-controls-overlay')).toBeNull();
  fireEvent.click(screen.getByText('Place'));
  expect(play).toHaveBeenCalledTimes(1);
});
