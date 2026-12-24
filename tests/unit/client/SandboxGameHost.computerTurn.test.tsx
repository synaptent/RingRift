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

const FULL = '15:00';

async function open(choice: string) {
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
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));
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
async function untilComputerMoved() {
  const page = await open('You and the computer');
  await page.press(3, 4);
  await page.press(3, 2);
  for (let i = 0; i < 100 && page.game().currentPlayer !== 1; i++) await page.wait(50);
  expect(page.game().currentPlayer).toBe(1);
  expect(page.guide()).toContain('is moving');
  return { ...page, left: page.clock(1) };
}

describe('the turn after the computer', () => {
  beforeEach(() => jest.useFakeTimers());
  afterEach(() => {
    jest.useRealTimers();
    jest.restoreAllMocks();
    localStorage.clear();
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
