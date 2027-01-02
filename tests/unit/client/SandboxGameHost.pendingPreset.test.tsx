import '@testing-library/jest-dom';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { Link, MemoryRouter, Route, Routes } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';
import { gameApi } from '../../../src/client/services/api';
import * as local from '../../../src/client/services/LocalGameStorage';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'player' } }),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({
  ...jest.requireActual('../../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn(),
}));

const savedFetch = global.fetch;
type Game = Awaited<ReturnType<typeof gameApi.createGame>>;
const created = { id: 'hosted' } as Game;

beforeEach(() => {
  global.fetch = jest.fn(async () => ({ ok: false, status: 503 }) as Response);
  jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
  jest.spyOn(gameApi, 'createGame').mockResolvedValue(created);
  jest.mocked(checkOpponents).mockReset().mockResolvedValue('service');
});
afterEach(() => {
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
  toast.remove();
});

async function retainedBoard() {
  render(
    <MemoryRouter initialEntries={['/sandbox?preset=sq8-2h']}>
      <SandboxProvider>
        <Link to="/sandbox?preset=hex8-1h-1ai">Play Hex8</Link>
        <Routes>
          <Route path="/sandbox" element={<SandboxGameHost />} />
          <Route path="/game/hosted" element={<p>Hosted game</p>} />
        </Routes>
      </SandboxProvider>
    </MemoryRouter>
  );
  const board = await screen.findByTestId('board-view');
  expect(gameApi.createGame).not.toHaveBeenCalled();
  return board;
}
const start = () => fireEvent.click(screen.getByText('Play Hex8'));
const setup = () => screen.getByRole('button', { name: 'Change setup' });

it.each(['success', 'failure'])(
  'keeps the prior game mounted until creation returns %s',
  async (outcome) => {
    const board = await retainedBoard();
    let settle!: () => void;
    jest.mocked(gameApi.createGame).mockImplementationOnce(
      () =>
        new Promise((resolve, reject) => {
          settle = () => (outcome === 'success' ? resolve(created) : reject(new Error('Offline')));
        })
    );
    start();
    expect(await screen.findByText('Creating your game…')).toBeVisible();
    fireEvent.click(setup());
    expect(board).toBeInTheDocument();
    expect(setup()).toBeDisabled();
    expect(screen.queryByRole('button', { name: 'Start game' })).not.toBeInTheDocument();
    const errors = jest.spyOn(console, 'error').mockImplementation(() => {});
    await act(async () => settle());
    expect(gameApi.createGame).toHaveBeenCalledTimes(1);
    if (outcome === 'success') {
      expect(screen.getByText('Hosted game')).toBeVisible();
    } else {
      expect(errors).toHaveBeenCalledWith(
        expect.stringContaining('falling back'),
        expect.any(Error)
      );
      expect(setup()).toBeEnabled();
      fireEvent.click(setup());
      expect(screen.getByRole('button', { name: 'Start game' })).toBeEnabled();
    }
  }
);

it('still cancels the reversible preset check when returning to setup', async () => {
  await retainedBoard();
  let finish!: () => void;
  jest.mocked(checkOpponents).mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = () => resolve('service');
      })
  );
  start();
  expect(await screen.findByText('Checking AI opponents…')).toBeVisible();
  expect(setup()).toBeEnabled();
  fireEvent.click(setup());
  await act(async () => finish());
  expect(screen.getByRole('button', { name: 'Start game' })).toBeEnabled();
  expect(gameApi.createGame).not.toHaveBeenCalled();
});

it('returns to setup without reopening the completed rules introduction', async () => {
  render(
    <MemoryRouter initialEntries={['/sandbox']}>
      <SandboxProvider>
        <SandboxGameHost />
      </SandboxProvider>
    </MemoryRouter>
  );
  const openRules = () =>
    fireEvent.click(screen.getByRole('button', { name: 'See the rules first' }));
  openRules();
  const intro = within(screen.getByRole('dialog', { name: 'RingRift onboarding' }));
  for (let i = 0; i < 3; i++) fireEvent.click(intro.getByRole('button', { name: 'Next' }));
  fireEvent.click(intro.getByRole('button', { name: 'Start the guided game' }));
  expect(await screen.findByTestId('board-view')).toBeVisible();
  expect(document.body).toHaveTextContent('Best of two');

  fireEvent.click(setup());
  expect(screen.queryByRole('dialog', { name: 'RingRift onboarding' })).not.toBeInTheDocument();
  expect(screen.getByRole('button', { name: 'Start game' })).toBeEnabled();
  openRules();
  expect(screen.getByRole('heading', { name: 'Welcome to RingRift!' })).toBeVisible();
});

it.each(['learn-basics', 'learn-basics-hex8'])(
  'loads %s as guided local practice even with a signed-in player',
  async (id) => {
    localStorage.setItem('ringrift_sandbox_mode', 'debug');
    render(
      <MemoryRouter initialEntries={['/sandbox?preset=' + id]}>
        <SandboxProvider>
          <Routes>
            <Route path="/sandbox" element={<SandboxGameHost />} />
          </Routes>
        </SandboxProvider>
      </MemoryRouter>
    );
    expect(await screen.findByTestId('board-view')).toBeInTheDocument();
    expect(checkOpponents).not.toHaveBeenCalled();
    expect(gameApi.createGame).not.toHaveBeenCalled();
    expect(localStorage.getItem('ringrift_sandbox_mode')).toBe('beginner');
    expect(document.body.textContent).toContain('Best of two');
  }
);

function guidedSetup() {
  let current!: ReturnType<typeof useSandbox>;
  function Probe() {
    current = useSandbox();
    return null;
  }
  localStorage.setItem('ringrift_sandbox_mode', 'debug');
  render(
    <MemoryRouter initialEntries={['/sandbox']}>
      <SandboxProvider>
        <Probe />
        <Routes>
          <Route path="/sandbox" element={<SandboxGameHost />} />
        </Routes>
      </SandboxProvider>
    </MemoryRouter>
  );
  return () => current;
}

const introChoices = [
  { board: 'hex8', count: 2, rules: {} },
  { board: 'hex8', count: 3, rules: {} },
  { board: 'hex8', count: 2, rules: { level: 'expert' } },
  { board: 'square8', count: 2, rules: { classic: true } },
  { board: 'square8', count: 2, rules: { edges: 'sides' } },
] as const;
it.each(introChoices)('keeps $board, $count seats and $rules after the intro', async (choice) => {
  const { board, count, rules } = choice;
  const read = guidedSetup();
  act(() => read().setConfig((c) => ({ ...c, boardType: board, numPlayers: count, rules })));
  // The offer names the rules and the target that this game then has.
  const offer = screen.getByText(/This game:/).textContent;
  fireEvent.click(screen.getByRole('button', { name: 'See the rules first' }));
  const intro = within(screen.getByRole('dialog', { name: 'RingRift onboarding' }));
  const next = () => fireEvent.click(intro.getByRole('button', { name: 'Next' }));
  next();
  next();
  if ('classic' in rules) {
    expect(intro.getByText('Rings out')).toBeVisible();
    expect(intro.queryByText('Points')).toBeNull();
  }
  if (count > 2) {
    expect(intro.getByText('23 spaces win, whatever the others hold.')).toBeVisible();
  }
  next();
  fireEvent.click(intro.getByRole('button', { name: 'Start the guided game' }));
  expect(await screen.findByTestId('board-view')).toBeVisible();
  const current = read();
  expect(current.isBeginnerMode).toBe(true);
  expect(current.sandboxEngine?.bestOfTwoActive).toBe(true);
  const state = current.sandboxEngine!.getGameState();
  expect(state.boardType).toBe(board);
  expect(state.players.map((p) => p.type)).toEqual(['human', ...Array(count - 1).fill('ai')]);
  // The guided game has the simple rules unless others were chosen.
  expect(state.rulesOptions).toEqual(rulesForNewGame(board, count, { level: 'simple', ...rules }));
  expect(offer).toMatch(
    'classic' in rules
      ? /2 players, classic rules\.$/
      : 'edges' in rules
        ? /2 players, joined edges, 54 points win\.$/
        : 'level' in rules
          ? /2 players, expert rules, 120 points win\.$/
          : new RegExp(`simple rules, ${state.rulesOptions?.pointsTarget} points win\\.$`)
  );
  expect(checkOpponents).not.toHaveBeenCalled();
  expect(gameApi.createGame).not.toHaveBeenCalled();
});

it.each([
  ['square8', 'g2'],
  ['hex8', 'd1'],
] as const)(
  'keeps a second tap on the introduction start from placing a ring on %s',
  async (board, cell) => {
    const read = guidedSetup();
    act(() => read().setConfig((c) => ({ ...c, boardType: board })));
    fireEvent.click(screen.getByRole('button', { name: 'See the rules first' }));
    const intro = within(screen.getByRole('dialog', { name: 'RingRift onboarding' }));
    for (let i = 0; i < 3; i++) fireEvent.click(intro.getByRole('button', { name: 'Next' }));

    const tap = async (target: Element, time: number) => {
      await act(async () => {
        for (const type of ['pointerdown', 'click']) {
          const event = new MouseEvent(type, {
            bubbles: true,
            detail: 1,
            clientX: 552,
            clientY: 713,
          });
          fireEvent(target, Object.defineProperty(event, 'timeStamp', { value: time }));
        }
      });
    };

    await tap(intro.getByRole('button', { name: 'Start the guided game' }), 1000);
    const field = await screen.findByTestId('board-view');
    const firstCell = within(field).getByLabelText(new RegExp(`^Cell ${cell}\\.`));
    const moves = () => read().sandboxEngine?.getGameState().moveHistory;
    await tap(firstCell, 1120);
    expect(moves()).toHaveLength(0);
    await tap(firstCell, 1450);
    expect(moves()).toHaveLength(1);
  }
);

const testBoards = ['square8', 'square10', 'square19', 'hex8', 'hexagonal'] as const;
it.each(testBoards.flatMap((board) => [2, 3, 4].map((count) => ({ board, count }))))(
  'offers guided Best of two on $board for $count players',
  async ({ board, count }) => {
    const read = guidedSetup();
    act(() => read().setConfig((c) => ({ ...c, boardType: board, numPlayers: count })));
    fireEvent.click(screen.getByRole('button', { name: 'Start the guided game' }));
    expect(await screen.findByTestId('board-view')).toBeInTheDocument();
    const current = read();
    expect(current.isBeginnerMode).toBe(true);
    expect(current.sandboxEngine?.bestOfTwoActive).toBe(true);
    const state = current.sandboxEngine!.getGameState();
    expect(state.boardType).toBe(board);
    expect(state.players.map((p) => p.type)).toEqual(['human', ...Array(count - 1).fill('ai')]);
    expect(document.body.textContent).toContain('Best of two');
    expect(document.body.textContent).toContain('How this works');
    expect(checkOpponents).not.toHaveBeenCalled();
    expect(gameApi.createGame).not.toHaveBeenCalled();
  }
);
