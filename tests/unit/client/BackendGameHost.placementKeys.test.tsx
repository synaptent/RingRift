import { act, fireEvent, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import { useAuth } from '../../../src/client/contexts/AuthContext';
import { GameProvider } from '../../../src/client/contexts/GameContext';
import { BackendGameHost } from '../../../src/client/pages/BackendGameHost';
import { getValidMoves } from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({ useAuth: jest.fn() }));
jest.mock('../../../src/client/utils/errorReporting', () => ({
  isErrorReportingEnabled: () => false,
}));

function preview() {
  const gameState = createTestGameState({ boardType: 'square8', currentPlayer: 1 });
  jest
    .mocked(useAuth)
    .mockReturnValue({ user: gameState.players[0] } as unknown as ReturnType<typeof useAuth>);
  const listeners = new Map<string, Array<(payload: unknown) => void>>();
  const emit = jest.fn();
  jest.mocked(io).mockReturnValue({
    connected: true,
    io: { on: jest.fn(), off: jest.fn() },
    disconnect: jest.fn(),
    emit,
    on: (name: string, fn: (payload: unknown) => void) =>
      listeners.set(name, [...(listeners.get(name) ?? []), fn]),
  } as unknown as ReturnType<typeof io>);
  const deliver = (name: string, payload?: unknown) =>
    listeners.get(name)?.forEach((handle) => handle(payload));
  const { container } = render(
    <MemoryRouter>
      <GameProvider>
        <BackendGameHost gameId={gameState.id} />
      </GameProvider>
    </MemoryRouter>
  );
  act(() => {
    deliver('connect');
    deliver('game_state', {
      data: { gameId: gameState.id, gameState, validMoves: getValidMoves(gameState) },
    });
  });
  const cell = container.querySelector<HTMLElement>('[data-x="3"][data-y="4"]');
  if (!cell) throw new Error('Missing placement cell');
  expect(cell).toBeVisible();
  fireEvent.click(cell);
  fireEvent.click(cell);
  const moves = () =>
    emit.mock.calls.filter(([type]) => type === 'player_move' || type === 'player_move_by_id');
  expect(moves()).toHaveLength(0);
  return moves;
}

function commitPreview(moves: ReturnType<typeof preview>) {
  fireEvent.keyDown(document.body, { key: 'Enter' });
  expect(moves()).toHaveLength(1);
  const [event, payload] = moves()[0];
  expect(event).toBe('player_move');
  expect(payload.move.moveType).toBe('place_ring');
  expect(JSON.parse(payload.move.position)).toMatchObject({
    to: { x: 3, y: 4 },
    placementCount: 2,
  });
}

it.each([
  { repeat: true },
  { isComposing: true },
  { keyCode: 229 },
  { metaKey: true },
  { ctrlKey: true },
  { altKey: true },
  { shiftKey: true },
])('keeps the placement pending on Enter with %j', (init) => {
  const moves = preview();
  fireEvent.keyDown(document.body, { key: 'Enter', ...init });
  expect(moves()).toHaveLength(0);
  commitPreview(moves);
});

function openPlacementHelp() {
  const help = screen.getByTestId('turn-guide-help');
  help.focus();
  fireEvent.click(help, { detail: 0 });
  const close = screen.getByRole('button', { name: 'Close' });
  expect(close).toHaveFocus();
  return { help, close };
}

it('closes placement help on Escape without withdrawing the selected rings', () => {
  const moves = preview();
  const { help, close } = openPlacementHelp();
  fireEvent.keyDown(close, { key: 'Escape' });
  expect(close).not.toBeInTheDocument();
  expect(help).toHaveFocus();
  expect(moves()).toHaveLength(0);
  commitPreview(moves);
});

it('does not submit on page Enter while the placement lesson is open', () => {
  const moves = preview();
  const { close } = openPlacementHelp();
  close.blur();
  expect(document.body).toHaveFocus();
  fireEvent.keyDown(document.body, { key: 'Enter' });
  expect(moves()).toHaveLength(0);
  fireEvent.keyDown(document.body, { key: 'Escape' });
  expect(close).not.toBeInTheDocument();
  commitPreview(moves);
});

it('does not confirm the preview behind the controls dialog', () => {
  const moves = preview();
  fireEvent.keyDown(document.body, { key: '?' });
  expect(screen.getByTestId('board-controls-overlay')).toBeVisible();
  fireEvent.keyDown(document.body, { key: 'Enter' });
  expect(moves()).toHaveLength(0);
  fireEvent.keyDown(document.body, { key: 'Escape' });
  expect(screen.queryByTestId('board-controls-overlay')).toBeNull();
  fireEvent.keyDown(document.body, { key: 'Escape', repeat: true });
  commitPreview(moves);
});

it.each([{ isComposing: true }, { keyCode: 229 }])(
  'does not clear a preview on Escape during composition (%j)',
  (init) => {
    const moves = preview();
    fireEvent.keyDown(document.body, { key: 'Escape', ...init });
    commitPreview(moves);
  }
);

it('still allows a fresh confirmation', () => commitPreview(preview()));

it('still cancels on plain Escape', () => {
  const moves = preview();
  fireEvent.keyDown(document.body, { key: 'Escape' });
  fireEvent.keyDown(document.body, { key: 'Enter' });
  expect(moves()).toHaveLength(0);
});

function previewWithFocusOnLanding() {
  const moves = preview();
  const landing = document.querySelector<HTMLButtonElement>('button[data-x="5"][data-y="4"]');
  if (!landing) throw new Error('Missing landing two spaces from the preview');
  act(() => landing.focus());
  expect(landing).toHaveFocus();
  return { landing, moves };
}

it('still lets a player move on a focused landing alongside placement help', () => {
  const { landing, moves } = previewWithFocusOnLanding();
  openPlacementHelp();
  act(() => landing.focus());
  expect(landing).toHaveFocus();
  fireEvent.keyDown(landing, { key: 'Enter' });
  expect(moves()).toHaveLength(1);
  expect(JSON.parse(moves()[0][1].move.position)).toMatchObject({
    to: { x: 3, y: 4 },
    placementCount: 2,
  });
});

it.each([
  { key: 'Enter', ctrlKey: true },
  { key: ' ', metaKey: true },
  { key: ' ', shiftKey: true },
  { key: 'Enter', altKey: true },
  { key: 'Enter', isComposing: true },
  { key: 'Enter', keyCode: 229 },
  { key: ' ', isComposing: true },
  { key: ' ', keyCode: 229 },
])('keeps a focused landing pending for %j until a plain press', (init) => {
  const { landing, moves } = previewWithFocusOnLanding();
  expect(fireEvent.keyDown(landing, init)).toBe(false);
  expect(moves()).toHaveLength(0);
  fireEvent.keyDown(landing, { key: init.key });
  expect(moves()).toHaveLength(1);
  expect(JSON.parse(moves()[0][1].move.position)).toMatchObject({
    to: { x: 3, y: 4 },
    placementCount: 2,
  });
});

it('ignores a landing activation already handled in capture', () => {
  const { landing, moves } = previewWithFocusOnLanding();
  landing.addEventListener('keydown', (event) => event.preventDefault(), {
    capture: true,
    once: true,
  });
  fireEvent.keyDown(landing, { key: 'Enter' });
  expect(moves()).toHaveLength(0);
  commitPreview(moves);
});

it.each([{ isComposing: true }, { keyCode: 229 }])(
  'preserves the placement if Escape is used in composition on the board (%j)',
  (init) => {
    const { landing, moves } = previewWithFocusOnLanding();
    fireEvent.keyDown(landing, { key: 'Escape', ...init });
    commitPreview(moves);
  }
);

it('cannot play on the board behind Controls if focus returns there', () => {
  const { landing, moves } = previewWithFocusOnLanding();
  fireEvent.keyDown(landing, { key: '?' });
  expect(screen.getByTestId('board-controls-overlay')).toBeVisible();
  act(() => landing.focus());
  expect(landing).toHaveFocus();
  fireEvent.keyDown(landing, { key: 'Enter' });
  expect(moves()).toHaveLength(0);
  fireEvent.keyDown(screen.getByTestId('board-controls-overlay'), { key: 'Escape' });
  expect(screen.queryByTestId('board-controls-overlay')).toBeNull();
  commitPreview(moves);
});
