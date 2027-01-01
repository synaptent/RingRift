import { useLayoutEffect } from 'react';
import { act, configure, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { toast } from 'react-hot-toast';
import { MemoryRouter } from 'react-router-dom';
import { SandboxProvider, useSandbox } from '../../../src/client/contexts/SandboxContext';
import { SandboxGameHost } from '../../../src/client/pages/SandboxGameHost';
import { CUSTOM_SCENARIOS_STORAGE_KEY } from '../../../src/client/sandbox/scenarioTypes';
import { gameApi, type GameSummary } from '../../../src/client/services/api';
import * as local from '../../../src/client/services/LocalGameStorage';
import { getSquareCell } from './SandboxGameHost.testUtils';

let mockViewer: string | null | undefined;
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({
    isLoading: mockViewer === undefined,
    user: mockViewer ? { id: mockViewer } : null,
  }),
}));

// A busy test machine can stall the whole page for longer than the usual second.
configure({ asyncUtilTimeout: 5_000 });

const savedFetch = global.fetch;
afterEach(() => {
  global.fetch = savedFetch;
  jest.restoreAllMocks();
  localStorage.clear();
  toast.remove();
});

it.each([
  { action: 'switching accounts', viewer: 'next' },
  { action: 'signing out', viewer: null },
  { action: 'checking the session', viewer: undefined },
  { action: 'changing setup', viewer: 'first' },
])(
  'shows the local board instead of the previous replay on the first commit after $action',
  async ({ action, viewer }) => {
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
    if (action === 'changing setup') {
      fireEvent.click(screen.getByRole('button', { name: 'Change setup' }));
      expect(screen.queryByTestId('board-view')).toBeNull();
      layouts.length = 0;
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Start game' }));
      });
      expect(context.sandboxEngine).not.toBe(engine);
      expect(layouts[0]).toMatch(/^8x8/);
      expect(layouts).not.toContainEqual(expect.stringMatching(/^Hex 8/));
      expect(screen.getByTestId('board-view')).toHaveAccessibleName(/^8x8/);
      expect(screen.queryByText('Watching a replay')).toBeNull();
      await act(async () => {
        fireEvent.click(getSquareCell(2, 3));
      });
      expect(context.sandboxEngine?.getGameState().currentPhase).toBe('movement');

      // Opening a new replay must still return to this board and its placement.
      const current = context.sandboxEngine;
      const sidebar = screen.getByTestId('sandbox-advanced-sidebar-panels');
      if (!sidebar.hasAttribute('open')) fireEvent.click(within(sidebar).getByText('More'));
      fireEvent.click(await within(sidebar).findByText('Game Replay'));
      const reopened = await screen.findByText(game.id);
      await act(async () => {
        fireEvent.click(reopened);
      });
      expect(screen.getByTestId('board-view')).toHaveAccessibleName(/^Hex 8/);
      fireEvent.click(screen.getByRole('button', { name: 'Exit Replay' }));
      expect(screen.getByTestId('board-view')).toHaveAccessibleName(/^8x8/);
      expect(context.sandboxEngine).toBe(current);
      expect(current?.getGameState().currentPhase).toBe('movement');
      return;
    }
    // The save dialog snapshots its opening position and can outlive the replay.
    fireEvent.click(within(tools).getByRole('button', { name: 'Save this position' }));
    const name = () => screen.getByPlaceholderText('My saved game');
    fireEvent.change(name(), { target: { value: 'Previous replay' } });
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
    expect(name()).toHaveValue('');
    fireEvent.change(name(), { target: { value: 'My game' } });
    fireEvent.click(screen.getByRole('button', { name: 'Save' }));
    expect(JSON.parse(localStorage.getItem(CUSTOM_SCENARIOS_STORAGE_KEY) ?? '[]')).toMatchObject([
      {
        name: 'My game',
        boardType: 'square8',
        state: {
          currentPhase: 'movement',
          board: { stacks: { '3,4': { rings: [1] } } },
        },
      },
    ]);
  }
);
