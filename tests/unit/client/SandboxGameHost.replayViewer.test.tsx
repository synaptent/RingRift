import { useLayoutEffect } from 'react';
import { act, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { gameApi, type GameSummary } from '../../../src/client/services/api';
import * as local from '../../../src/client/services/LocalGameStorage';
import { getSquareCell } from './SandboxGameHost.testUtils';

let mockViewer: string | null;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ isLoading: false, user: mockViewer ? { id: mockViewer } : null }),
}));

const savedFetch = global.fetch;
afterEach(() => {
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
});

it.each(['next', null])(
  'restores the local board on the first commit for viewer %s',
  async (viewer) => {
    mockViewer = 'first';
    global.fetch = jest.fn(async () => new Response(null, { status: 503 }));
    jest.spyOn(local, 'getPendingCount').mockResolvedValue(0);
    const game: GameSummary = {
      id: 'previous',
      boardType: 'hex8',
      status: 'completed',
      maxPlayers: 2,
      playerCount: 2,
      moveCount: 0,
      createdAt: '2026-01-01T00:00:00Z',
    };
    jest.spyOn(gameApi, 'getUserGames').mockResolvedValue({
      games: [game],
      pagination: { total: 1, offset: 0, limit: 100, hasMore: false },
    });
    jest.spyOn(gameApi, 'getGameDetails').mockResolvedValue({
      ...game,
      isRated: false,
      allowSpectators: false,
      updatedAt: game.createdAt,
      players: [{ id: 'first', username: 'First', rating: 1200 }],
    });
    jest.spyOn(gameApi, 'getGameHistory').mockResolvedValue({
      gameId: game.id,
      totalMoves: 0,
      moves: [],
    });

    let context!: ReturnType<typeof useSandbox>;
    const layouts: (string | null)[] = [];
    function Host() {
      context = useSandbox();
      useLayoutEffect(() => {
        const board = screen.queryByTestId('board-view');
        if (board) layouts.push(board.getAttribute('aria-label'));
      });
      return <SandboxGameHost />;
    }
    const page = () => (
      <MemoryRouter initialEntries={['/sandbox?preset=sq8-2h']}>
        <SandboxProvider>
          <Host />
        </SandboxProvider>
      </MemoryRouter>
    );
    const view = render(page());
    const original = (await screen.findByTestId('board-view')).getAttribute('aria-label');
    expect(original).toMatch(/^8x8/);
    await act(async () => {
      fireEvent.click(getSquareCell(3, 4));
    });
    const engine = context.sandboxEngine;
    expect(engine?.getGameState().currentPhase).toBe('movement');

    const tools = screen.getByTestId('sandbox-advanced-sidebar-panels');
    if (!tools.hasAttribute('open')) fireEvent.click(within(tools).getByText('More'));
    fireEvent.click(await within(tools).findByText('Game Replay'));
    const row = await screen.findByText(game.id);
    await act(async () => {
      fireEvent.click(row);
    });
    expect(screen.getByTestId('board-view')).toHaveAccessibleName(/^Hex 8/);
    // A refreshed profile for the current user must not exit replay.
    view.rerender(page());
    expect(screen.getByTestId('board-view')).toHaveAccessibleName(/^Hex 8/);
    layouts.length = 0;
    mockViewer = viewer;
    await act(async () => {
      view.rerender(page());
    });
    expect(layouts[0]).toBe(original);
    expect(screen.getByTestId('board-view')).toHaveAccessibleName(/^8x8/);
    expect(screen.queryByText('Fork')).toBeNull();
    expect(context.sandboxEngine).toBe(engine);
    expect(engine?.getGameState().currentPhase).toBe('movement');
  }
);
