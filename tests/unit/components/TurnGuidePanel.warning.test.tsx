import { fireEvent, render, screen } from '@testing-library/react';
import { TurnGuidePanel } from '../../../src/client/components/game/TurnGuidePanel';

const warning = 'That stack cannot land there. Press a marked space.';
const guide = { title: 'Now move 3 or more spaces', text: 'Press a marked space.', topic: null };

function showGuide(
  boardTop: number,
  boardBottom: number,
  messageTop: number,
  tableTop = 0,
  guideTop = messageTop
) {
  const height = window.innerHeight;
  const box = (top: number, bottom: number) => ({ top, bottom, height: bottom - top }) as DOMRect;
  jest.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (
    this: HTMLElement
  ) {
    if (this.classList.contains('game-table')) return box(tableTop, messageTop + 300);
    if (this.classList.contains('game-table-guide')) return box(guideTop, messageTop + 120);
    if (this.classList.contains('game-table-board')) return box(boardTop, boardBottom);
    if (this.dataset.testid === 'invalid-move-reason') return box(messageTop, messageTop + 48);
    return box(0, 0);
  });
  render(
    <div className="game-table">
      <div className="game-table-board" />
      <div className="game-table-guide">
        <TurnGuidePanel phase="movement" guide={guide} warning={warning} />
      </div>
    </div>
  );
  const message = screen.getByText(warning);
  expect(screen.getByRole('status').contains(message)).toBe(true);
  return {
    height,
    message,
    resizeBoard: (top: number, bottom: number) => {
      boardTop = top;
      boardBottom = bottom;
      fireEvent.resize(window);
    },
    scrollToGuide: () => {
      messageTop = height - 60;
      fireEvent.scroll(window);
    },
  };
}

afterEach(() => jest.restoreAllMocks());

it('keeps a clipped reason above the board without capturing the next tap', () => {
  const { message, scrollToGuide } = showGuide(
    148,
    window.innerHeight + 35,
    window.innerHeight + 78
  );
  expect(message.classList.contains('pointer-events-none')).toBe(true);
  expect(parseFloat(message.style.top) + window.innerHeight + 78 + 48).toBeLessThan(148);
  scrollToGuide();
  expect(message.style.top).toBe('');
});

it('uses the gap below a scrolled board when the last line of feedback is cut off', () => {
  const { message, height } = showGuide(-25, window.innerHeight - 92, window.innerHeight - 17);
  const top = height - 17 + parseFloat(message.style.top);
  expect(top).toBeGreaterThan(height - 92);
  expect(top + 48).toBeLessThanOrEqual(height);
});

it('does not float over Undo when the board starts directly under the toolbar', () => {
  const { message } = showGuide(114, 464, window.innerHeight + 24, 114, 479);
  expect(message.style.top).toBe('');
});

it('keeps the running clock and next action clear below a scrolled board', () => {
  const { message } = showGuide(0, 281, window.innerHeight + 24, 0, 301);
  expect(message.style.top).toBe('');
});

it('uses the clear gap below when the toolbar fills the space above', () => {
  const { message, height } = showGuide(114, 400, window.innerHeight + 24, 114, 500);
  expect(height + 24 + parseFloat(message.style.top)).toBeGreaterThan(400);
});

it('leaves an already readable reason inline', () => {
  const { message } = showGuide(70, 400, 480);
  expect(message.style.top).toBe('');
});

it('falls back to the inline reason when resizing leaves no room clear of the board', () => {
  const { message, height, resizeBoard } = showGuide(
    148,
    window.innerHeight,
    window.innerHeight + 10
  );
  expect(message.style.top).not.toBe('');
  resizeBoard(0, height);
  expect(message.style.top).toBe('');
  expect(message.classList.contains('pointer-events-none')).toBe(false);
});

it('offers an inline return label only beside the choice clock without announcing it twice', () => {
  const { rerender } = render(
    <TurnGuidePanel phase="line_processing" guide={guide} countdownMs={30000} />
  );
  const timer = screen.getByTestId('decision-countdown');
  const confirmation = screen.getByText(/Online/);
  expect(timer.contains(confirmation)).toBe(true);
  expect(confirmation.classList.contains('choice-connection')).toBe(true);
  expect(confirmation.getAttribute('aria-hidden')).toBe('true');
  rerender(<TurnGuidePanel phase="movement" guide={guide} />);
  expect(screen.queryByText(/Online/)).toBeNull();
});
