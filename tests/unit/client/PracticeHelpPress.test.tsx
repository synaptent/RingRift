import { useEffect, useState } from 'react';
import { flushSync } from 'react-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { BoardControlsOverlay } from '../../../src/client/components/BoardControlsOverlay';
import {
  TeachingOverlay,
  useTeachingOverlay,
} from '../../../src/client/components/TeachingOverlay';
import { ResignButton } from '../../../src/client/components/ResignButton';
import { usePressGuard, useRematchPress } from '../../../src/client/hooks/useRematchPress';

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

it.each(['Last cell', 'Final position'])(
  'does not turn a double tap skipping the final position on %s into a rematch',
  (target) => {
    const start = jest.fn();
    function Ending({ done }: { done: boolean }) {
      const { playAgain } = useRematchPress(start, false);
      return done ? (
        <button data-rematch-choice="" onClick={playAgain}>
          Play again
        </button>
      ) : (
        <main data-local-game="">
          <button>Last cell</button>
          <p>Final position</p>
        </main>
      );
    }

    const { rerender } = render(<Ending done={false} />);
    tap(screen.getByText(target), 1000);
    rerender(<Ending done />);
    const next = screen.getByText('Play again');
    tap(next, 1110, 332);
    tap(next, 1230);
    expect(start).not.toHaveBeenCalled();
    tap(next, 1299, 345);
    expect(start).toHaveBeenCalledTimes(1);
  }
);

it('remembers a tap on guide text that the same tap replaces', () => {
  const start = jest.fn();
  function Ending() {
    const [done, setDone] = useState(false);
    const { playAgain } = useRematchPress(start, false);
    useEffect(() => {
      // As useBoardPlayback does: the result is on screen before the click reaches the document.
      const skip = () => flushSync(() => setDone(true));
      window.addEventListener('click', skip, { capture: true, once: true });
      return () => window.removeEventListener('click', skip, true);
    }, []);
    return (
      <main data-local-game="">
        {done ? (
          <button data-rematch-choice="" onClick={playAgain}>
            Play again
          </button>
        ) : (
          <p>The result follows</p>
        )}
      </main>
    );
  }

  render(<Ending />);
  tap(screen.getByText('The result follows'), 1000);
  tap(screen.getByText('Play again'), 1110);
  expect(start).not.toHaveBeenCalled();
  tap(screen.getByText('Play again'), 1400);
  expect(start).toHaveBeenCalledTimes(1);
});

it.each(['Continue the game', 'Play again'])(
  'keeps a second tap on %s from placing a ring on the newly exposed board',
  (label) => {
    const place = jest.fn();
    function Game() {
      const [playing, start] = useState(false);
      const { guard, playAgain } = useRematchPress(() => start(true), playing);
      if (playing) {
        return (
          <main {...guard}>
            <button onClick={place}>Place</button>
          </main>
        );
      }
      return label === 'Play again' ? (
        <button onClick={playAgain}>{label}</button>
      ) : (
        <button data-game-start="" onClick={() => start(true)}>
          {label}
        </button>
      );
    }

    render(<Game />);
    tap(screen.getByText(label), 1000);
    const cell = screen.getByText('Place');
    tap(cell, 1076, 332);
    expect(place).not.toHaveBeenCalled();
    tap(cell, 1150, 333);
    expect(place).toHaveBeenCalledTimes(1);
  }
);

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

function openLesson() {
  function Turn() {
    const { currentTopic, showTopic, hideTopic, openingGuard } = useTeachingOverlay();
    return (
      <>
        <button onClick={(event) => showTopic('capturing', event)}>How this works</button>
        {currentTopic && (
          <TeachingOverlay
            topic={currentTopic}
            position="bottom-right"
            isOpen
            onClose={hideTopic}
            openingGuard={openingGuard}
          />
        )}
      </>
    );
  }

  render(<Turn />);
  tap(screen.getByText('How this works'), 1000);
  return screen.getByLabelText('Close');
}

it('keeps the lesson open when Close appears under the second tap on help', () => {
  const close = openLesson();
  tap(close, 1091);
  expect(close.isConnected).toBe(true);
  tap(close, 1410);
  expect(close.isConnected).toBe(false);
});

it('allows closing the new lesson right away at another spot or by keyboard', () => {
  const close = openLesson();
  tap(close, 1091, 280);
  expect(close.isConnected).toBe(false);

  tap(screen.getByText('How this works'), 1900);
  fireEvent.click(screen.getByLabelText('Close'));
  expect(screen.queryByLabelText('Close')).toBeNull();
});

it.each(['dialog-overlay', 'cancel-button', 'confirm-button'])(
  'keeps rapid taps on Resign from activating %s',
  (target) => {
    const resign = jest.fn();
    render(<ResignButton onResign={resign} />);
    tap(screen.getByTestId('resign-button'), 1000);
    const exposed = screen.getByTestId(`resign-${target}`);
    tap(exposed, 1080);
    expect(resign).not.toHaveBeenCalled();
    expect(exposed.isConnected).toBe(true);
    tap(exposed, 1220);
    expect(resign).not.toHaveBeenCalled();
    expect(exposed.isConnected).toBe(true);

    tap(exposed, 1300);
    expect(resign).toHaveBeenCalledTimes(target === 'confirm-button' ? 1 : 0);
    expect(screen.queryByRole('alertdialog')).toBeNull();
  }
);

async function pressAgain(target: string) {
  const user = userEvent.setup({ delay: null });
  const resign = jest.fn();
  render(<ResignButton onResign={resign} />);
  const opener = screen.getByTestId('resign-button');
  // Both clicks are at the same point. Include the browser's mouse focus step.
  const clock = jest.spyOn(Event.prototype, 'timeStamp', 'get').mockReturnValue(1000);
  await user.click(opener);
  clock.mockReturnValue(1080);
  await user.click(screen.getByTestId(`resign-${target}`));
  clock.mockRestore();
  return { user, resign, opener };
}

it('allows focus to move to the warning text on a later tap', async () => {
  const { user } = await pressAgain('dialog-overlay');
  const warning = screen.getByRole('region');
  await user.click(warning);
  expect(warning).toHaveFocus();
});

it.each(['dialog-overlay', 'confirm-button'])(
  'keeps focus on Keep playing after an ignored repeat over %s',
  async (target) => {
    const { user, resign, opener } = await pressAgain(target);
    expect(screen.getByTestId('resign-cancel-button')).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(resign).not.toHaveBeenCalled();
    expect(opener).toHaveFocus();
  }
);

it.each(['Keep playing', 'backdrop'])('does not place a ring by tapping %s twice', (way) => {
  const play = jest.fn();
  const resign = jest.fn();
  function Table() {
    const { guard, guardDismiss } = usePressGuard();
    return (
      <>
        <ResignButton onResign={resign} guardDismiss={guardDismiss} />
        <main {...guard}>
          <button onClick={play}>Place</button>
        </main>
      </>
    );
  }
  render(<Table />);
  fireEvent.click(screen.getByTestId('resign-button'));
  const close =
    way === 'backdrop' ? screen.getByTestId('resign-dialog-overlay') : screen.getByText(way);
  tap(close, 1000);
  expect(screen.queryByRole('alertdialog')).toBeNull();
  tap(screen.getByText('Place'), 1075);
  expect(resign).not.toHaveBeenCalled();
  expect(play).not.toHaveBeenCalled();
  tap(screen.getByText('Place'), 1400);
  expect(play).toHaveBeenCalledTimes(1);
});

it('does not divert Enter to Play again after a repeated tap on See the board', async () => {
  const start = jest.fn();
  function Result() {
    const { playAgain, guard } = useRematchPress(start, false);
    const [open, setOpen] = useState(true);
    return open ? (
      <button key="board" data-rematch-choice="" onClick={() => setOpen(false)}>
        See the board
      </button>
    ) : (
      <main data-local-game="" {...guard}>
        <button data-rematch-choice="" onClick={playAgain}>
          Play again
        </button>
      </main>
    );
  }

  render(<Result />);
  const user = userEvent.setup({ delay: null });
  const clock = jest.spyOn(Event.prototype, 'timeStamp', 'get').mockReturnValue(1000);
  try {
    await user.click(screen.getByText('See the board'));
    clock.mockReturnValue(1080);
    const play = screen.getByText('Play again');
    await user.click(play);
    expect(start).not.toHaveBeenCalled();
    clock.mockReturnValue(1299);
    await user.click(play);
    expect(start).not.toHaveBeenCalled();
    expect(play).not.toHaveFocus();
    await user.keyboard('{Enter}');
    expect(start).not.toHaveBeenCalled();
    clock.mockReturnValue(1300);
    await user.click(play);
    expect(play).toHaveFocus();
    expect(start).toHaveBeenCalledTimes(1);
  } finally {
    clock.mockRestore();
  }
});

it.each([
  ['Place a ring', 'Land here'],
  ['Place a ring', 'Three rings'],
  ['Take all or part?', 'Pay a ring'],
  ['Player 1', 'Undo'],
  ['Clear selection', 'Picked stack'],
  ['Picked stack', 'Clear selection'],
  ['Take for free', 'Pay a ring'],
  ['Pay a ring', 'Take for free'],
  ['Jump here', 'Decline jump'],
  ['Decline jump', 'Jump here'],
  ['How this works', 'Land here'],
  ['Land here', 'How this works'],
  ['Land here', 'Undo'],
  ['Undo', 'Land here'],
  ['Undo', 'Reset'],
])('keeps a touch on %s from activating %s after scrolling', (from, to) => {
  const act = jest.fn();
  function Game() {
    const { guard } = usePressGuard();
    return (
      <>
        <header className="game-top-bar" {...guard}>
          <button onClick={act}>
            <span>Undo</span>
          </button>
          <button onClick={act}>Reset</button>
        </header>
        <main {...guard}>
          <p>Player 1</p>
          <button onClick={act}>Land here</button>
          <button onClick={act}>Jump here</button>
          <button onClick={act}>Picked stack</button>
          <div className="game-table-guide">
            <h2>Place a ring</h2>
            <button data-ring-count={3} onClick={act}>
              Three rings
            </button>
            <p>Take all or part?</p>
            <button onClick={act}>Clear selection</button>
            <button onClick={act}>Take for free</button>
            <button onClick={act}>Pay a ring</button>
            <button data-optional-step="capture" onClick={act}>
              Decline jump
            </button>
            <button data-turn-help="" onClick={act}>
              How this works
            </button>
          </div>
        </main>
      </>
    );
  }
  render(<Game />);
  const origin = screen.getByText(from);
  const target = screen.getByText(to);
  fireEvent.pointerDown(origin, { pointerType: 'touch' });
  fireEvent.touchStart(origin);
  fireEvent.touchEnd(origin);
  // A jump offer can disappear as the game advances.
  if (from === 'Decline jump') origin.remove();
  const canFocus = fireEvent.mouseDown(target, { button: 0 });
  fireEvent.click(target, { detail: 1 });
  expect(act).not.toHaveBeenCalled();
  expect(canFocus).toBe(false);

  fireEvent.click(target, { detail: 0 });
  expect(act).toHaveBeenCalledTimes(1);
  tap(target, 2000);
  expect(act).toHaveBeenCalledTimes(2);
});

it.each([
  ['beside the button, page still', 0, 0, 1],
  ['beside the button, page moved', 0, 40, 0],
  ['far from the button, page still', 60, 0, 0],
])('a touch on text %s', (_, distance, shift, presses) => {
  const act = jest.fn();
  function Game() {
    const { guard } = usePressGuard();
    return (
      <main className="game-table-guide" {...guard}>
        <h2>Place a ring</h2>
        <button onClick={act}>Two rings</button>
      </main>
    );
  }
  render(<Game />);
  const text = screen.getByText('Place a ring');
  const button = screen.getByText('Two rings');
  const place = (top: number) => {
    const box = { left: 100, top, right: 144, bottom: top + 44 } as DOMRect;
    jest.spyOn(button, 'getBoundingClientRect').mockReturnValue(box);
  };
  place(200);
  fireEvent.pointerDown(text, { pointerType: 'touch' });
  fireEvent.touchStart(text, { changedTouches: [{ clientX: 120, clientY: 190 - distance }] });
  fireEvent.touchEnd(text);
  place(200 - shift);
  fireEvent.mouseDown(button, { button: 0 });
  fireEvent.click(button, { detail: 1 });
  expect(act).toHaveBeenCalledTimes(presses);
});

it('a click without a touch is not compared with the touch before it', () => {
  const act = jest.fn();
  function Game() {
    const { guard } = usePressGuard();
    return (
      <main {...guard}>
        <button onClick={act}>Land here</button>
        <div className="game-table-guide">
          <button onClick={act}>How this works</button>
        </div>
      </main>
    );
  }
  render(<Game />);
  tap(screen.getByText('Land here'), 1000);
  expect(act).toHaveBeenCalledTimes(1);
  const help = screen.getByText('How this works');
  fireEvent.mouseDown(help, { button: 0 });
  fireEvent.click(help, { detail: 1 });
  expect(act).toHaveBeenCalledTimes(2);
});
