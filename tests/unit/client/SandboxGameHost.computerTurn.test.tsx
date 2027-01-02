/** The player's turn begins once the computer's move has been shown. */
import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { ThemeProvider } from '../../../src/client/contexts/ThemeContext';
import { SoundProvider } from '../../../src/client/contexts/SoundContext';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import * as replay from '../../../src/client/components/ReplayPanel';
import * as board from '../../../src/client/components/sandbox/SandboxBoardSection';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: null }),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({
  ...jest.requireActual('../../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn().mockResolvedValue('local_heuristic'),
}));
jest.mock('../../../src/client/hooks/useSandboxAIServiceStatus', () => ({
  useSandboxAIServiceStatus: () => ({ state: {}, actions: { resetForNewGame: jest.fn() } }),
}));

// The computer's play follows from the game's seed. Left to chance it now and then ends its turn
// by declining a jump, which leaves nothing to show.
const PLAIN_MOVE = 1;
const DECLINED_JUMP = 3;
let mockSeed = PLAIN_MOVE;
jest.mock('../../../src/shared/utils/rng', () => ({
  ...jest.requireActual('../../../src/shared/utils/rng'),
  generateGameSeed: () => mockSeed,
}));

const FULL = '15:00';

async function open(choice: string, players = 2) {
  const surface = jest
    .spyOn(board, 'SandboxBoardSection')
    .mockReturnValue(<div data-testid="board-view" />);
  let state!: ReturnType<typeof useSandbox>;
  function Host() {
    state = useSandbox();
    return <SandboxGameHost />;
  }
  render(
    <ThemeProvider>
      <MemoryRouter initialEntries={['/sandbox']}>
        <AccessibilityProvider>
          <SoundProvider>
            <SandboxProvider>
              <Host />
            </SandboxProvider>
          </SoundProvider>
        </AccessibilityProvider>
      </MemoryRouter>
    </ThemeProvider>
  );
  fireEvent.click(screen.getByLabelText(new RegExp(`^${choice}`)));
  if (players > 2) {
    fireEvent.click(screen.getByRole('button', { name: 'More options' }));
    fireEvent.click(screen.getByRole('button', { name: players + ' players' }));
  }
  await act(async () => {
    const name = players > 2 ? 'Start the guided game' : 'Start game';
    fireEvent.click(screen.getByRole('button', { name }));
  });
  const wait = (ms: number) => act(() => jest.advanceTimersByTimeAsync(ms));
  return {
    wait,
    game: () => (state.sandboxEngine as ClientSandboxEngine).getGameState(),
    view: () => surface.mock.calls.at(-1)?.[0] as board.SandboxBoardSectionProps,
    guide: () => screen.getByTestId('turn-guide').textContent ?? '',
    clock: (player: number) => screen.getByTestId(`player-clock-${player}`).textContent,
    press: async (x: number, y: number) => {
      await act(async () => {
        surface.mock.calls.at(-1)?.[0].onCellClick({ x, y });
      });
    },
  };
}

/** Plays the first turn and waits until the computer has answered. */
async function untilTurnReturns(seed: number) {
  mockSeed = seed;
  const page = await open('You and the computer');
  await page.press(3, 4);
  await page.press(3, 2);
  for (let i = 0; i < 100 && page.game().currentPlayer !== 1; i++) await page.wait(50);
  expect(page.game().currentPlayer).toBe(1);
  const answer = page.game().moveHistory.filter((move) => move.player === 2);
  return { ...page, left: page.clock(1), answer: answer.map((move) => move.type) };
}

/** The same, with the computer's move still on show. */
async function untilComputerMoved() {
  const page = await untilTurnReturns(PLAIN_MOVE);
  expect(page.guide()).toContain('is moving');
  return page;
}

describe('the turn after the computer', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
    localStorage.clear();
  });

  it('warns when saving the latest position starts the human clock', async () => {
    jest.spyOn(replay, 'ReplayPanel').mockReturnValue(<div />);
    const { wait } = await untilComputerMoved();
    const details = screen.getByTestId('sandbox-advanced-sidebar-panels');
    if (!details.hasAttribute('open')) {
      fireEvent.click(screen.getByText('More'));
      await wait(1);
    }
    fireEvent.click(screen.getByRole('button', { name: 'Save latest position' }));
    const dialog = screen.getByRole('dialog', { name: 'Save Game State' });
    expect(dialog).toHaveAccessibleDescription('Your live game clock is running.');
  });

  it('shows the computer still moving before the next computer takes over', async () => {
    mockSeed = PLAIN_MOVE;
    const { wait, game, guide, press } = await open('You and the computer', 3);
    await press(4, 3);
    await press(4, 0);
    for (let i = 0; i < 160 && game().currentPlayer !== 3; i++) await wait(50);
    expect(game().currentPlayer).toBe(3);
    const current = (seat: number) =>
      screen.getByTestId('player-panel-' + seat).getAttribute('aria-current');
    expect(guide()).toContain('Computer 2 is moving');
    expect(guide()).not.toContain('Your turn');
    expect(current(2)).toBe('true');
    expect(current(3)).toBeNull();

    const moves = game().moveHistory.length;
    fireEvent.pointerDown(screen.getByTestId('board-view'));
    expect(game().moveHistory).toHaveLength(moves);
    expect(guide()).toContain('Computer 3');
    expect(current(3)).toBe('true');
  });

  it('begins, with its clock, once the move has been shown', async () => {
    const { wait, guide, clock, view, left } = await untilComputerMoved();
    expect(left).not.toBe(FULL);
    let shown = 0;
    while (guide().includes('is moving') && shown < 20_000) {
      expect(clock(1)).toBe(left);
      expect(view().validTargets).toEqual([]);
      await wait(50);
      shown += 50;
    }
    expect(shown).toBeGreaterThan(300);
    expect(shown).toBeLessThan(6000);
    expect(guide()).toContain('Your turn');
    expect(view().validTargets.length).toBeGreaterThan(0);
    await wait(2100);
    expect(clock(1)).not.toBe(left);
  });

  it.each([
    ['the board is pressed', () => fireEvent.pointerDown(screen.getByTestId('board-view'))],
    [
      'the page is hidden',
      () => {
        jest.spyOn(document, 'hidden', 'get').mockReturnValue(true);
        fireEvent(document, new Event('visibilitychange'));
      },
    ],
  ])('begins at once when %s', async (_name, interrupt) => {
    const { wait, guide, clock, left } = await untilComputerMoved();
    await act(async () => {
      interrupt();
    });
    expect(guide()).toContain('Your turn');
    await wait(2100);
    expect(clock(1)).not.toBe(left);
  });

  it.each([
    { mover: 'computer', end: 'board press' },
    { mover: 'computer', end: 'closing Controls' },
    { mover: 'friend', end: 'board press' },
    { mover: 'friend', end: 'animation ending' },
  ])(
    'returns the next instruction beside the pinned board ($mover, $end)',
    async ({ mover, end }) => {
      const page = mover === 'friend' ? await open('You and a friend') : await untilComputerMoved();
      const { guide, game, wait } = page;
      if (mover === 'friend') {
        await page.press(3, 4);
        await page.press(3, 2);
        expect(guide()).toContain('skips the animation');
        expect(page.view().validTargets).toEqual([]);
      }
      const surface = screen.getByTestId('board-view');
      const board = surface.closest<HTMLElement>('.game-table-board');
      const panel = screen.getByTestId('turn-guide').closest<HTMLElement>('.game-table-guide');
      if (!board || !panel) throw new Error('Missing practice board or turn guide');
      // Scrolling to read the score leaves the board in place.
      board.style.top = '24px';
      jest.spyOn(board, 'getBoundingClientRect').mockReturnValue({
        ...board.getBoundingClientRect(),
        top: 24,
        bottom: 216,
      });
      jest.spyOn(panel, 'getBoundingClientRect').mockReturnValue({
        ...panel.getBoundingClientRect(),
        top: -326,
      });
      const scroll = jest.spyOn(window, 'scrollBy').mockImplementation(() => {});
      const media = window.matchMedia;
      const moves = game().moveHistory.length;
      try {
        window.matchMedia = (query) => ({ ...media(query), matches: query.includes('landscape') });
        if (end === 'animation ending') {
          await wait(6500);
        } else if (end === 'board press') {
          fireEvent.pointerDown(surface);
        } else {
          fireEvent.keyDown(document.body, { key: '?' });
          const close = screen.getByTestId('board-controls-close-button');
          await wait(6500);
          expect(guide()).toContain('Your turn');
          expect(close).toHaveFocus();
          expect(scroll).not.toHaveBeenCalled();
          fireEvent.keyDown(close, { key: 'Escape' });
        }
        expect(guide()).toContain(mover === 'friend' ? 'Player 2: place a ring' : 'Your turn');
        expect(page.view().validTargets.length).toBeGreaterThan(0);
        expect(game().moveHistory).toHaveLength(moves);
        expect(scroll).toHaveBeenCalledTimes(1);
        expect(scroll).toHaveBeenCalledWith({ top: -350, behavior: 'instant' });
        // Reading Controls without another move should keep the current scroll.
        fireEvent.keyDown(document.body, { key: '?' });
        fireEvent.click(screen.getByTestId('board-controls-close-button'));
        expect(scroll).toHaveBeenCalledTimes(1);
      } finally {
        window.matchMedia = media;
      }
    }
  );

  it('begins at once when the computer declines a jump, as its move has been shown', async () => {
    const { wait, game, guide, clock, view, left, answer } = await untilTurnReturns(DECLINED_JUMP);
    expect(answer).toContain('move_stack');
    expect(answer).toContain('skip_capture');
    expect(view().boardState.stacks).toEqual(game().board.stacks);
    expect(view().validTargets.length).toBeGreaterThan(0);
    expect(guide()).toContain('Your turn');
    await wait(2100);
    expect(clock(1)).not.toBe(left);
  });

  it.each(['capture', 'chain_capture'])(
    'waits for the landing marks before asking for a %s decision',
    async (phase) => {
      const { game, press, view, guide, wait } = await open('You and a friend');
      const finish = () => fireEvent.pointerDown(screen.getByTestId('board-view'));
      const decline = () => screen.queryByRole('button', { name: "Don't jump" });
      // d8 and f8 give the second player an optional jump. If declined,
      // the first player can jump from b8 over d8 and must then jump f8.
      await press(3, 4);
      await press(3, 0);
      finish();
      await press(5, 4);
      await press(5, 0);
      if (phase === 'chain_capture') {
        finish();
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: "Don't jump" }));
        });
        await press(1, 0);
        await press(4, 0);
      }

      expect(game().currentPhase).toBe(phase);
      const moves = game().moveHistory.length;
      expect(view().decisionHighlights).toBeUndefined();
      expect(view().validTargets).toEqual([]);
      expect(guide()).toContain('Press the board to skip ahead.');
      expect(guide()).not.toContain('Press a marked space');
      expect(decline()).toBeNull();

      if (phase === 'capture') finish();
      else {
        for (let i = 0; i < 30 && !view().decisionHighlights; i++) await wait(100);
      }
      expect(game().moveHistory).toHaveLength(moves);
      expect(view().decisionHighlights?.highlights).toContainEqual({
        positionKey: phase === 'capture' ? '2,0' : '6,0',
        intensity: 'primary',
      });
      if (phase === 'capture') {
        expect(guide()).toContain('You can jump a stack');
        expect(decline()).toBeVisible();
      } else {
        expect(guide()).toContain('Keep jumping');
        expect(decline()).toBeNull();
      }
    }
  );

  it('leaves the clocks of two people at one screen alone', async () => {
    const { press, wait, guide, clock } = await open('You and a friend');
    await press(3, 4);
    await press(3, 2);
    expect(guide()).not.toContain('is moving');
    expect(clock(2)).toBe(FULL);
    await wait(500);
    expect(clock(2)).toBe('14:59');
  });
});
