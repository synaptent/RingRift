import { act, render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { BrowserRouter } from 'react-router-dom';
import LobbyPage from '../../src/client/pages/LobbyPage';
import { gameApi, gameViewerSession } from '../../src/client/services/api';
import { io } from 'socket.io-client';

// Mock dependencies
jest.mock('../../src/client/services/api');
jest.mock('socket.io-client');
jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'test-user', rating: 1700 } }),
}));

const mockNavigate = jest.fn();
jest.mock('react-router-dom', () => ({
  ...jest.requireActual('react-router-dom'),
  useNavigate: () => mockNavigate,
}));

// Mock socket
const mockSocket = {
  connected: true,
  io: { on: jest.fn(), off: jest.fn() },
  auth: {} as { token?: string },
  connect: jest.fn(),
  on: jest.fn(),
  emit: jest.fn(),
  disconnect: jest.fn(),
};

(io as jest.Mock).mockReturnValue(mockSocket);

// Helper to create mock games
function createMockGame(overrides = {}) {
  const room = {
    id: 'game-1',
    boardType: 'square8',
    maxPlayers: 2,
    isRated: true,
    allowSpectators: true,
    status: 'waiting',
    timeControl: {
      type: 'blitz',
      initialTime: 600,
      increment: 0,
    },
    player1: {
      id: 'user-1',
      username: 'Player1',
      rating: 1500,
    },
    player1Id: 'user-1',
    player2Id: null,
    player3Id: null,
    player4Id: null,
    createdAt: new Date(),
    updatedAt: new Date(),
    ...overrides,
  };
  // An overridden host normally changes both representations of the seat.
  if (!('player1Id' in overrides)) room.player1Id = room.player1?.id;
  return room;
}

describe('LobbyPage', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    (gameApi.getGames as jest.Mock).mockReset().mockResolvedValue({ games: [] });
    (gameApi.getUserGames as jest.Mock).mockReset().mockResolvedValue({ games: [] });
    localStorage.setItem(
      'token',
      'header.' + btoa(JSON.stringify({ userId: 'test-user' })) + '.sig'
    );
  });

  afterEach(() => {
    localStorage.clear();
  });

  it.each([
    [90, '1m 30s'],
    [119, '1m 59s'],
    [600, '10m'],
  ] as const)(
    'shows all %i starting seconds before joining a game',
    async (initialTime, duration) => {
      const game = createMockGame({
        id: 'custom-clock',
        timeControl: { type: 'blitz', initialTime, increment: 3 },
      });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [game] });
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
      const room = within(await screen.findByTestId('lobby-game-custom-clock'));
      expect(room.getByText(duration + ' +3s')).toBeVisible();
      expect(room.getByRole('button', { name: 'Join Game' })).toBeEnabled();
    }
  );

  it.each([
    { isRated: undefined },
    { isRated: null },
    { isRated: 'false' },
    { isRated: 0 },
    { timeControl: undefined },
    { timeControl: null },
  ])('refreshes unconfirmed terms before offering a new seat (%j)', async (fields) => {
    const neighbor = createMockGame({ id: 'other', isRated: false });
    (gameApi.getAvailableGames as jest.Mock)
      .mockResolvedValueOnce({ games: [createMockGame(fields), neighbor] })
      .mockResolvedValueOnce({ games: [createMockGame(), neighbor] });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    const card = () => within(screen.getByTestId('lobby-game-game-1'));
    expect(card().queryByRole('button', { name: 'Join Game' })).toBeNull();
    expect(
      card().getByText('isRated' in fields ? 'Rated status unknown' : 'Clock unavailable')
    ).toBeVisible();
    if ('isRated' in fields) expect(card().queryByText('Rated')).toBeNull();
    expect(card().getByRole('button', { name: /Watch/ })).toBeEnabled();
    const adjacent = within(screen.getByTestId('lobby-game-other'));
    expect(adjacent.getByRole('button', { name: 'Join Game' })).toBeEnabled();
    const refresh = card().getByRole('button', { name: 'Refresh games' });
    refresh.focus();
    await act(async () => {
      fireEvent.click(refresh);
    });
    const join = card().getByRole('button', { name: 'Join Game' });
    expect(join).toHaveFocus();
    expect(fireEvent.keyDown(join, { key: 'Enter', repeat: true })).toBe(false);
    expect(fireEvent.keyDown(join, { key: 'Enter' })).toBe(true);
    expect(card().getByText('Rated')).toBeVisible();
    expect(card().getByText('10m +0s')).toBeVisible();
    expect(gameApi.joinGame).not.toHaveBeenCalled();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  describe('computer seats in lobby offers', () => {
    const game = (fields = {}) =>
      createMockGame({
        id: 'mixed',
        maxPlayers: 4,
        isRated: false,
        ...fields,
      });
    async function show(room: ReturnType<typeof game>) {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [room] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      return within(screen.getByTestId('lobby-game-mixed'));
    }

    it.each([
      { state: { aiOpponents: { count: 1 } }, occupied: 2, label: 'Includes 1 computer' },
      {
        state: JSON.stringify({ aiOpponents: { count: 2 } }),
        occupied: 3,
        label: 'Includes 2 computers',
      },
    ])(
      'reports reservations inside the displayed total, including on Join ($label)',
      async ({ state, occupied, label }) => {
        const card = await show(game({ gameState: state }));
        expect(card.getByText(occupied + '/4 players')).toBeVisible();
        expect(card.getByText(label)).toBeVisible();
        const join = card.getByRole('button', { name: 'Join Game' });
        expect(join).toHaveAccessibleDescription(new RegExp(occupied + '/4 players.*' + label));
        expect(join).toBeEnabled();
        expect(gameApi.getGame).not.toHaveBeenCalled();
      }
    );

    it('never shows more computers than the seats left after the human players', async () => {
      const card = await show(
        game({ player2Id: 'guest', gameState: { aiOpponents: { count: 12 } } })
      );
      expect(card.getByText('4/4 players')).toBeVisible();
      expect(card.getByText('Includes 2 computers')).toBeVisible();
      expect(card.queryByRole('button', { name: 'Join Game' })).toBeNull();
      expect(card.getByRole('button', { name: 'Game Full' })).toBeDisabled();
    });

    it('updates the mix even when a new seat lookup reports the same total', async () => {
      const card = await show(game({ player2Id: 'guest' }));
      const join = () => card.getByRole('button', { name: 'Join Game' });
      const old = join();
      expect(old).not.toHaveAccessibleDescription(/computer/i);
      const changed = mockSocket.on.mock.calls.find(([name]) => name === 'lobby:game_joined')?.[1];
      const update = async (details: ReturnType<typeof game>) => {
        (gameApi.getGame as jest.Mock).mockResolvedValueOnce(details);
        await act(async () => changed({ gameId: 'mixed', playerCount: 2 }));
        expect(card.getByText('2/4 players')).toBeVisible();
      };
      await update(game({ gameState: { aiOpponents: { count: 1 } } }));
      expect(join()).not.toBe(old);
      expect(join()).toHaveAccessibleDescription(/Includes 1 computer/);
      await update(game({ player2Id: 'new-guest' }));
      expect(card.queryByText(/Includes/)).toBeNull();
      expect(join()).not.toHaveAccessibleDescription(/computer/i);
      expect(gameApi.joinGame).not.toHaveBeenCalled();
    });

    it.each([
      undefined,
      { aiOpponents: { count: 0 } },
      { aiOpponents: { count: '1' } },
      '{bad json',
    ])(
      'avoids claiming a computer from an absent or invalid count (case %#)',
      async (gameState) => {
        const card = await show(game({ gameState }));
        expect(card.getByText('1/4 players')).toBeVisible();
        expect(card.queryByText(/Includes/)).toBeNull();
        expect(card.getByRole('button', { name: 'Join Game' })).not.toHaveAccessibleDescription(
          /computer/i
        );
      }
    );
  });

  describe('lobby action descriptions', () => {
    const button = (id: string, name: string | RegExp) =>
      within(screen.getByTestId('lobby-game-' + id)).getByRole('button', { name });

    async function show(games: ReturnType<typeof createMockGame>[]) {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
    }

    it('identifies the host, stakes, seats and clock before joining or watching', async () => {
      const fast = createMockGame({
        id: 'fast',
        player1: { id: 'one', username: 'Lin', rating: 1500 },
        timeControl: { type: 'blitz', initialTime: 90, increment: 3 },
      });
      const slow = createMockGame({
        id: 'slow',
        boardType: 'hex8',
        maxPlayers: 3,
        isRated: false,
        player1: { id: 'two', username: 'Sam', rating: 1700 },
      });
      await show([fast, slow]);
      for (const name of ['Join Game', /Watch/]) {
        expect(button('fast', name)).toHaveAccessibleDescription(
          /Lin's Game.*Rated.*1\/2 players.*8x8.*1m 30s \+3s.*1500.*Game ID fast$/
        );
        expect(button('slow', name)).toHaveAccessibleDescription(
          /Sam's Game.*Unrated.*1\/3 players.*Hex 8.*10m \+0s.*1700.*Game ID slow$/
        );
      }
      expect(within(screen.getByTestId('lobby-game-slow')).getByText('Unrated')).toBeVisible();
      expect(gameApi.joinGame).not.toHaveBeenCalled();
    });

    it('distinguishes two identical offers and updates a changed last seat before accepting it', async () => {
      const first = createMockGame({ id: 'practice-001', maxPlayers: 3, isRated: false });
      const second = { ...first, id: 'practice-002' };
      await show([first, second]);
      const join = () => button(first.id, 'Join Game');
      const old = join();
      expect(old).toHaveAccessibleDescription(/Unrated.*1\/3 players.*Game ID practice-001$/);
      expect(button(second.id, 'Join Game')).toHaveAccessibleDescription(/Game ID practice-002$/);
      old.focus();
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({
        games: [second, { ...first, isRated: true, player2Id: 'guest' }],
      });
      const reload = mockSocket.on.mock.calls.find(
        ([event]) => event === 'lobby:my_games_changed'
      )?.[1];
      await act(async () => reload());
      expect(join()).not.toBe(old);
      expect(join()).toHaveAccessibleDescription(/Rated.*2\/3 players.*Game ID practice-001$/);
      expect(button(second.id, 'Join Game')).toHaveAccessibleDescription(
        /Unrated.*1\/3 players.*Game ID practice-002$/
      );
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      (gameApi.joinGame as jest.Mock).mockResolvedValueOnce({ id: first.id });
      await userEvent.setup().click(join());
      expect(gameApi.joinGame).toHaveBeenCalledTimes(1);
      expect(mockNavigate.mock.calls).toEqual([['/game/' + first.id]]);
    });

    it('ties Return, Leave and Cancel to their own seats without announcing invitation codes', async () => {
      const mine = createMockGame({
        id: 'host',
        player1: { id: 'test-user', username: 'Local' },
        allowSpectators: false,
        inviteCode: 'invite-12345',
      });
      const other = createMockGame({ id: 'guest', maxPlayers: 3, player2Id: 'test-user' });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [mine, other] });
      await show([]);
      for (const name of ['Return to game', 'Cancel']) {
        expect(button('host', name)).toHaveAccessibleDescription(/Local's Game.*Game ID host$/);
        expect(button('host', name)).not.toHaveAccessibleDescription(/invite-12345/);
      }
      for (const name of ['Return to game', 'Leave game']) {
        expect(button('guest', name)).toHaveAccessibleDescription(/Player1's Game.*Game ID guest$/);
      }
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
    });
  });

  describe('live waiting room actions', () => {
    const viewer = { id: 'test-user', username: 'Viewer' };
    async function showRoom(
      before: Record<string, unknown>,
      after: Record<string, unknown>,
      mine = false
    ) {
      const list = mine ? gameApi.getGames : gameApi.getAvailableGames;
      if (mine) (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      (list as jest.Mock)
        .mockResolvedValueOnce({ games: [createMockGame({ maxPlayers: 3, ...before })] })
        .mockResolvedValueOnce({ games: [createMockGame({ maxPlayers: 3, ...after })] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      const reload = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:my_games_changed'
      )?.[1];
      const card = within(screen.getByTestId('lobby-game-game-1'));
      return {
        button: (name: string) => card.getByRole('button', { name }),
        title: () => card.getByRole('heading'),
        refresh: () => act(async () => reload()),
      };
    }

    it.each([
      { player2Id: 'another' },
      { isRated: true },
      { timeControl: { type: 'blitz', initialTime: 60, increment: 1 } },
    ])('requires a fresh Join press when the seat changes %j', async (change) => {
      const user = userEvent.setup();
      const { button, refresh, title } = await showRoom(
        { isRated: false },
        { isRated: false, ...change }
      );
      (gameApi.joinGame as jest.Mock).mockResolvedValueOnce({ id: 'game-1' });
      await user.pointer({ target: button('Join Game'), keys: '[MouseLeft>]' });
      await refresh();
      await user.pointer({ target: button('Join Game'), keys: '[/MouseLeft]' });
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(title()).toHaveFocus();
      await user.click(button('Join Game'));
      expect(gameApi.joinGame).toHaveBeenCalledTimes(1);
      expect(mockNavigate).toHaveBeenCalledWith('/game/game-1');
    });

    it('does not carry a Leave press into cancelling the last seat', async () => {
      const user = userEvent.setup();
      const { button, refresh, title } = await showRoom(
        { player1: viewer, player2Id: 'other' },
        { player1: viewer },
        true
      );
      (gameApi.leaveGame as jest.Mock).mockResolvedValueOnce(undefined);
      button('Leave game').focus();
      await user.keyboard('[Space>]');
      await refresh();
      await user.keyboard('[/Space]');
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
      expect(title()).toHaveFocus();
      await user.click(button('Cancel'));
      expect(gameApi.leaveGame).toHaveBeenCalledTimes(1);
    });

    it.each(['public', 'private', 'lookup', 'active', 'moved', 'unfocused'])(
      'keeps a delayed lobby update from dropping focus or activating a replacement (%s)',
      async (update) => {
        const user = userEvent.setup();
        const room = createMockGame({
          maxPlayers: 3,
          player1: viewer,
          player2Id: 'guest',
          allowSpectators: update !== 'private',
        });
        const neighbor = createMockGame({ id: 'other' });
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [neighbor] });
        (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [room] });
        await act(async () => {
          render(
            <BrowserRouter>
              <LobbyPage />
            </BrowserRouter>
          );
        });
        const card = () => within(screen.getByTestId('lobby-game-game-1'));
        const other = screen.getByRole('button', { name: 'Join Game' });
        const leave = card().getByRole('button', { name: 'Leave game' });
        if (update !== 'unfocused') {
          leave.focus();
          await user.keyboard('[Space>]');
        }
        const after = { ...room, player2Id: null };
        const active = { ...room, status: 'active', playerCount: 3, moveCount: 2 };
        const lookup = update === 'lookup';
        const read = lookup
          ? gameApi.getGame
          : update === 'active'
            ? gameApi.getUserGames
            : gameApi.getGames;
        const reply = lookup
          ? after
          : { games: update === 'active' ? [{ ...active, id: 'older' }, active] : [after] };
        let resolve!: () => void;
        (read as jest.Mock).mockReturnValueOnce(
          new Promise((done) => {
            resolve = () => done(reply);
          })
        );
        const event = lookup ? 'lobby:game_joined' : 'lobby:my_games_changed';
        const notify = mockSocket.on.mock.calls.find(([name]) => name === event)?.[1];
        await act(async () => {
          void notify({ gameId: room.id });
        });
        const status = card().getByRole('status');
        expect(status).toHaveTextContent('Updating seats');
        if (update === 'unfocused') expect(document.body).toHaveFocus();
        else expect(status).toHaveFocus();
        if (update === 'moved') {
          // user-event clicks any button focused on Space up, even without
          // a matching keydown. Test a deliberate focus move separately.
          await user.keyboard('[/Space]');
          other.focus();
        }

        await act(async () => resolve());
        if (update === 'active') {
          const resume = screen.getAllByRole('button', { name: 'Resume game' });
          expect(resume[1].closest('li')).toHaveFocus();
          expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
        } else {
          expect(card().getByRole('button', { name: 'Cancel' })).toBeEnabled();
          if (update === 'unfocused') expect(document.body).toHaveFocus();
          else if (update === 'moved') expect(other).toHaveFocus();
          else expect(card().getByRole('heading')).toHaveFocus();
        }
        if (update !== 'unfocused' && update !== 'moved') await user.keyboard('[/Space]');
        expect(gameApi.leaveGame).not.toHaveBeenCalled();
        expect(gameApi.joinGame).not.toHaveBeenCalled();
        expect(mockNavigate).not.toHaveBeenCalled();
      }
    );

    it.each([
      'cancellation',
      'failed lookup',
      'moved',
      'background',
      'manual retry',
      'socket recovery',
    ])('keeps keyboard position after a room disappears (%s)', async (scenario) => {
      const user = userEvent.setup();
      const room = createMockGame();
      const other = createMockGame({ id: 'neighbor' });
      (gameApi.getAvailableGames as jest.Mock)
        .mockResolvedValueOnce({ games: [room, other] })
        .mockResolvedValue({ games: [other] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      const event = (name: string) => mockSocket.on.mock.calls.find(([key]) => key === name)?.[1];
      const id = { gameId: room.id };
      const join = (gameId: string) =>
        within(screen.getByTestId('lobby-game-' + gameId)).getByRole('button', {
          name: 'Join Game',
        });
      const heading = screen.getByRole('heading', { name: /Open Games.*Multiplayer/i });
      if (scenario !== 'background') join(room.id).focus();
      if (scenario === 'cancellation') {
        await user.keyboard('[Space>]');
        await act(async () => event('lobby:game_cancelled')(id));
        expect(heading).toHaveFocus();
        await user.keyboard('[/Space]');
      } else {
        let fail!: () => void;
        (gameApi.getGame as jest.Mock).mockReturnValueOnce(
          new Promise((_, reject) => {
            fail = () => reject(new Error('lost reply'));
          })
        );
        await act(async () => {
          void event('lobby:game_joined')(id);
        });
        if (scenario === 'moved') join(other.id).focus();
        await act(async () => fail());
        const warning = screen.getByText(/waiting rooms may be missing/i);
        if (scenario === 'background') expect(document.body).toHaveFocus();
        else if (scenario === 'moved') expect(join(other.id)).toHaveFocus();
        else if (scenario === 'failed lookup') {
          expect(document.activeElement).toContainElement(warning);
          expect(document.body).not.toHaveFocus();
          await user.tab();
          expect(screen.getByRole('button', { name: 'Refresh games' })).toHaveFocus();
        } else {
          if (scenario === 'manual retry') {
            const retry = screen.getByRole('button', { name: 'Refresh games' });
            let finish!: () => void;
            (gameApi.getAvailableGames as jest.Mock).mockReturnValueOnce(
              new Promise((resolve) => {
                finish = () => resolve({ games: [other] });
              })
            );
            retry.focus();
            fireEvent.click(retry);
            expect(retry).toBeDisabled();
            // Chrome blurs the disabled button before the list resolves.
            retry.blur();
            await act(async () => finish());
          } else {
            await act(async () => event('lobby:game_cancelled')(id));
          }
          expect(warning).not.toBeInTheDocument();
          expect(heading).toHaveFocus();
        }
      }
      expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
      expect(join(other.id)).toBeEnabled();
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    describe('lobby control replacement', () => {
      it('keeps a requested recovery on Join after a delayed terms check', async () => {
        let finish!: () => void;
        (gameApi.getAvailableGames as jest.Mock)
          .mockResolvedValueOnce({ games: [createMockGame({ timeControl: null })] })
          .mockReturnValueOnce(
            new Promise((resolve) => {
              finish = () => resolve({ games: [createMockGame()] });
            })
          );
        await act(async () => {
          render(
            <BrowserRouter>
              <LobbyPage />
            </BrowserRouter>
          );
        });
        const card = () => within(screen.getByTestId('lobby-game-game-1'));
        const retry = card().getByRole('button', { name: 'Refresh games' });
        retry.focus();
        await act(async () => {
          fireEvent.click(retry);
        });
        expect(card().getByRole('status')).toHaveTextContent('Updating seats');
        await act(async () => finish());
        expect(card().getByRole('button', { name: 'Join Game' })).toHaveFocus();
        expect(gameApi.joinGame).not.toHaveBeenCalled();
      });

      const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
      afterEach(() => {
        if (clipboard) Object.defineProperty(navigator, 'clipboard', clipboard);
        else Reflect.deleteProperty(navigator, 'clipboard');
      });

      it.each(['full', 'new code', 'manual', 'unchanged', 'moved'])(
        'stays on the correct game after an invite update (%s)',
        async (change) => {
          const user = userEvent.setup();
          const write = jest
            .spyOn(navigator.clipboard, 'writeText')
            .mockRejectedValue(new Error('manual'));
          const host = { player1: viewer, inviteCode: 'room-123' };
          const { refresh, title, button } = await showRoom(
            host,
            change === 'full'
              ? { ...host, player2Id: 'guest', player3Id: 'another' }
              : { ...host, inviteCode: change === 'unchanged' ? host.inviteCode : 'room-456' },
            true
          );
          const copy = screen.getByRole('button', { name: /copy (the )?invite link/i });
          copy.focus();
          if (change === 'manual') {
            await user.keyboard('{Enter}');
            await user.tab();
            expect(
              screen.getByDisplayValue(window.location.origin + '/join/room-123')
            ).toHaveFocus();
          } else if (change === 'moved') button('Return to game').focus();
          else await user.keyboard('[Space>]');
          await refresh();
          if (change === 'unchanged') expect(copy).toHaveFocus();
          else if (change === 'moved') expect(button('Return to game')).toHaveFocus();
          else expect(title()).toHaveFocus();
          if (change !== 'manual' && change !== 'moved') await user.keyboard('[/Space]');
          if (change === 'manual' || change === 'unchanged') {
            expect(write.mock.calls).toEqual([[window.location.origin + '/join/room-123']]);
          } else expect(write).not.toHaveBeenCalled();
          if (change !== 'unchanged') {
            expect(
              screen.queryByDisplayValue(window.location.origin + '/join/room-123')
            ).toBeNull();
          }
          expect(gameApi.leaveGame).not.toHaveBeenCalled();
          expect(mockNavigate).not.toHaveBeenCalled();
        }
      );

      it.each(['Watch', 'Return to game', 'Refresh games'])(
        'returns to the same title if %s disappears',
        async (name) => {
          const mine = createMockGame({ player1: viewer });
          const open = createMockGame();
          const other = createMockGame({ id: 'neighbor' });
          const seated = name === 'Return to game';
          const after = name === 'Watch';
          const before = name === 'Refresh games' ? createMockGame({ timeControl: null }) : open;
          (gameApi.getAvailableGames as jest.Mock)
            .mockResolvedValueOnce({ games: seated ? [other] : [other, before] })
            .mockResolvedValueOnce({ games: after ? [other] : [other, open] });
          (gameApi.getGames as jest.Mock)
            .mockResolvedValueOnce({ games: seated ? [mine] : [] })
            .mockResolvedValueOnce({ games: after ? [mine] : [] });
          await act(async () => {
            render(
              <BrowserRouter>
                <LobbyPage />
              </BrowserRouter>
            );
          });
          const card = () => within(screen.getByTestId('lobby-game-game-1'));
          const old = card().getByRole('button', { name: name === 'Watch' ? /Watch/ : name });
          old.focus();
          const reload = mockSocket.on.mock.calls.find(
            ([key]) => key === 'lobby:my_games_changed'
          )?.[1];
          await act(async () => reload());
          expect(old).not.toBeInTheDocument();
          expect(card().getByRole('heading')).toHaveFocus();
          expect(gameApi.joinGame).not.toHaveBeenCalled();
          expect(mockNavigate).not.toHaveBeenCalled();
        }
      );
    });

    it('keeps a Join press through an unchanged seat refresh', async () => {
      const user = userEvent.setup();
      const { button, refresh } = await showRoom({}, { updatedAt: new Date(0) });
      (gameApi.joinGame as jest.Mock).mockResolvedValueOnce({ id: 'game-1' });
      await user.pointer({ target: button('Join Game'), keys: '[MouseLeft>]' });
      await refresh();
      await user.pointer({ target: button('Join Game'), keys: '[/MouseLeft]' });
      expect(gameApi.joinGame).toHaveBeenCalledTimes(1);
    });
  });

  it('sorts a confirmed rated game ahead of unconfirmed terms', async () => {
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({
      games: [createMockGame({ isRated: 'false' }), createMockGame({ id: 'confirmed' })],
    });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    fireEvent.change(screen.getByDisplayValue('Newest First'), { target: { value: 'rating' } });
    expect(screen.getAllByTestId(/^lobby-game-/)[0]).toHaveAttribute(
      'data-testid',
      'lobby-game-confirmed'
    );
  });

  it('keeps existing seats accessible when rated status is unknown', async () => {
    const mine = createMockGame({
      player1: { id: 'test-user', username: 'Me' },
      isRated: 'false',
      timeControl: null,
    });
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [] });
    (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [mine] });
    (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
      games: [{ ...mine, id: 'playing', status: 'active', isRated: undefined }],
    });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    const room = within(screen.getByTestId('lobby-game-game-1'));
    expect(room.getByRole('button', { name: 'Return to game' })).toBeEnabled();
    expect(room.getByRole('button', { name: 'Cancel' })).toBeEnabled();
    expect(room.getByText('Rated status unknown')).toBeVisible();
    const resume = screen.getByRole('button', { name: 'Resume game' });
    expect(resume.closest('li')).toHaveTextContent('Rated status unknown');
    fireEvent.click(resume);
    expect(mockNavigate).toHaveBeenCalledWith('/game/playing');
    expect(gameApi.joinGame).not.toHaveBeenCalled();
  });

  describe('recovering incomplete game lists', () => {
    const live = createMockGame({ id: 'live', status: 'active', moveCount: 5, playerCount: 2 });
    const renderLobby = () =>
      act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
    const retry = () => screen.getByRole('button', { name: 'Refresh games' });
    let errors: jest.SpyInstance;
    const messages: unknown[] = [];

    beforeEach(() => {
      errors = jest.spyOn(console, 'error').mockImplementation((message) => {
        messages.push(message);
      });
      (gameApi.getAvailableGames as jest.Mock).mockReset().mockResolvedValue({ games: [] });
    });

    afterEach(() => {
      errors.mockRestore();
      (gameApi.getAvailableGames as jest.Mock).mockReset();
      expect(messages.splice(0)).toEqual([
        expect.stringMatching(
          /^(Failed to fetch (active )?games:|Invalid rows in (public|own) lobby list)$/
        ),
      ]);
    });

    it.each(['public', 'own'])(
      'does not advertise an empty lobby when %s rooms fail',
      async (source) => {
        const request = (
          source === 'own' ? gameApi.getGames : gameApi.getAvailableGames
        ) as jest.Mock;
        request.mockRejectedValueOnce(new Error('private server detail'));
        (gameApi.getUserGames as jest.Mock).mockResolvedValue({ games: [live] });
        await renderLobby();
        expect(screen.queryByText(/No games available|0 games available|Be the first/i)).toBeNull();
        expect(screen.getByText(/waiting rooms may be missing/i)).toBeVisible();
        expect(screen.queryByText(/private server detail/)).toBeNull();
        expect(screen.getByRole('button', { name: 'Resume game' })).toBeEnabled();
        expect(request).toHaveBeenCalledTimes(1);

        let finish!: () => void;
        request.mockReturnValueOnce(
          new Promise((resolve) => {
            const found = createMockGame({
              id: 'found',
              player2Id: source === 'own' ? 'test-user' : null,
            });
            finish = () => resolve({ games: [found] });
          })
        );
        fireEvent.click(retry());
        expect(retry()).toBeDisabled();
        fireEvent.click(retry());
        expect(request).toHaveBeenCalledTimes(2);
        await act(async () => finish());
        expect(screen.getByTestId('lobby-game-found')).toBeVisible();
        const action = source === 'own' ? 'Return to game' : 'Join Game';
        expect(
          within(screen.getByTestId('lobby-game-found')).getByRole('button', { name: action })
        ).toBeEnabled();
        expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
        expect(gameApi.joinGame).not.toHaveBeenCalled();
        expect(gameApi.createGame).not.toHaveBeenCalled();
      }
    );

    it.each([
      { boardType: 'unrecognized' },
      { maxPlayers: 0 },
      { timeControl: { initialTime: -1, increment: 0 } },
    ])(
      'withdraws a public Join when the personal copy is unreadable (case %#)',
      async (invalid) => {
        const open = createMockGame();
        const mine = createMockGame({ player2Id: 'test-user' });
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
          games: [open, createMockGame({ id: 'other' })],
        });
        (gameApi.getGames as jest.Mock)
          .mockResolvedValueOnce({ games: [{ ...mine, ...invalid }] })
          .mockResolvedValueOnce({ games: [mine] });

        await renderLobby();
        expect(messages).toEqual(['Invalid rows in own lobby list']);
        expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
        expect(screen.getByText(/waiting rooms may be missing/i)).toBeVisible();
        const neighbor = within(screen.getByTestId('lobby-game-other'));
        expect(neighbor.getByRole('button', { name: 'Join Game' })).toBeEnabled();

        await act(async () => {
          fireEvent.click(retry());
        });
        const room = within(screen.getByTestId('lobby-game-game-1'));
        expect(room.getByRole('button', { name: 'Return to game' })).toBeEnabled();
        expect(room.queryByRole('button', { name: 'Join Game' })).toBeNull();
        expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
        expect(gameApi.joinGame).not.toHaveBeenCalled();
        expect(gameApi.leaveGame).not.toHaveBeenCalled();
      }
    );

    it('keeps usable rooms beside bad rows and distinguishes a successful empty retry', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({
        games: [null, createMockGame({ id: 'good' })],
      });
      await renderLobby();
      expect(messages).toEqual(['Invalid rows in public lobby list']);
      expect(screen.getByText(/waiting rooms may be missing/i)).toBeVisible();
      expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();
      await act(async () => {
        fireEvent.click(retry());
      });
      expect(screen.getByText('No games available')).toBeVisible();
      expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
    });

    it('warns about stale Resume links without hiding them and recovers on a personal update', async () => {
      (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({ games: [live] });
      await renderLobby();
      const refresh = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:my_games_changed'
      )?.[1];
      expect(refresh).toBeDefined();
      (gameApi.getUserGames as jest.Mock).mockRejectedValueOnce(new Error('offline'));
      await act(async () => refresh());
      expect(screen.getByRole('button', { name: 'Resume game' })).toBeEnabled();
      expect(screen.getByText(/games in progress may be out of date/i)).toBeVisible();
      expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
      await act(async () => refresh());
      expect(screen.queryByRole('button', { name: 'Refresh games' })).toBeNull();
      expect(screen.queryByRole('button', { name: 'Resume game' })).toBeNull();
    });
  });

  it.each(['public', 'own'])(
    'lets a player resume a live three-seat game before the %s waiting list responds',
    async (slow) => {
      jest.useFakeTimers();
      try {
        let release!: () => void;
        const pending = new Promise((resolve) => {
          release = () => resolve({ games: [] });
        });
        const empty = Promise.resolve({ games: [] });
        (gameApi.getAvailableGames as jest.Mock).mockReturnValueOnce(
          slow === 'public' ? pending : empty
        );
        (gameApi.getGames as jest.Mock).mockReturnValueOnce(slow === 'own' ? pending : empty);
        (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
          games: [
            createMockGame({
              id: 'clock-running',
              status: 'active',
              maxPlayers: 3,
              playerCount: 3,
              player3Id: 'test-user',
              moveCount: 19,
            }),
          ],
        });
        await act(async () => {
          render(
            <BrowserRouter>
              <LobbyPage />
            </BrowserRouter>
          );
        });
        // Do not advance the clock or let a findBy query advance it for us.
        fireEvent.click(screen.getByRole('button', { name: 'Resume game' }));
        expect(mockNavigate.mock.calls).toEqual([['/game/clock-running']]);
        expect(gameApi.joinGame).not.toHaveBeenCalled();
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
        expect(gameApi.getGames).toHaveBeenCalledTimes(1);
        expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);
        await act(async () => release());
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it.each([false, true])(
    'does not reopen Join after a lost reply when an active card is unreadable (neighbor %s)',
    async (neighbor) => {
      const room = createMockGame({ id: 'started' });
      const other = createMockGame({ id: 'open' });
      const active = { ...room, status: 'active', moveCount: 3, playerCount: 2 };
      const damaged = { ...active, createdAt: 'unreadable' };
      const live = { ...active, id: 'another', moveCount: 7 };
      const errors = jest.spyOn(console, 'error').mockImplementation(() => {});
      try {
        // Discovery returned before the join committed. The personal list saw the start.
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [room, other] });
        (gameApi.getUserGames as jest.Mock)
          .mockResolvedValueOnce({ games: [] })
          .mockResolvedValueOnce({ games: neighbor ? [damaged, live] : [damaged] })
          .mockResolvedValueOnce({ games: [active] });
        (gameApi.getGames as jest.Mock)
          .mockResolvedValueOnce({ games: [] })
          .mockRejectedValueOnce(new Error('offline'));
        (gameApi.joinGame as jest.Mock).mockRejectedValueOnce(new Error('lost reply'));
        await act(async () => {
          render(
            <BrowserRouter>
              <LobbyPage />
            </BrowserRouter>
          );
        });
        const card = () => screen.queryByTestId('lobby-game-started');
        await act(async () => {
          fireEvent.click(
            within(screen.getByTestId('lobby-game-started')).getByRole('button', {
              name: 'Join Game',
            })
          );
        });
        expect(card()).toBeNull();
        expect(screen.getByText(/games in progress may be out of date/i)).toBeVisible();
        expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();
        expect(screen.queryAllByRole('button', { name: 'Resume game' })).toHaveLength(
          Number(neighbor)
        );
        expect(errors).toHaveBeenCalledWith('Invalid rows in active lobby list');
        expect(errors).toHaveBeenCalledWith('Failed to fetch games:', expect.any(Error));
        // A delayed announcement must not restore the stale Join button either.
        const created = mockSocket.on.mock.calls.find(
          ([name]) => name === 'lobby:game_created'
        )?.[1];
        act(() => created(room));
        expect(card()).toBeNull();
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
        });
        expect(card()).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: 'Resume game' }));
        expect(mockNavigate.mock.calls).toEqual([['/game/started']]);
        expect(gameApi.joinGame).toHaveBeenCalledTimes(1);
        expect(gameApi.leaveGame).not.toHaveBeenCalled();
      } finally {
        errors.mockRestore();
      }
    }
  );

  it.each(['paged', 'legacy'])(
    'keeps Resume and offers Refresh when a single %s response repeats a game',
    async (layout) => {
      const live = createMockGame({
        id: 'still-live',
        status: 'active',
        playerCount: 2,
        moveCount: 19,
      });
      const other = { ...live, id: 'another', moveCount: 7 };
      const pagination = { total: 2, offset: 0, limit: 20, hasMore: false };
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      (gameApi.getUserGames as jest.Mock)
        .mockResolvedValueOnce({ games: [live, other], pagination })
        .mockResolvedValueOnce({
          games: [other, { ...other }],
          ...(layout === 'paged' ? { pagination } : {}),
        })
        .mockResolvedValueOnce({ games: [other], pagination: { ...pagination, total: 1 } });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      const changed = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:my_games_changed'
      )?.[1];
      await act(async () => changed());
      expect(screen.getAllByRole('button', { name: 'Resume game' })).toHaveLength(2);
      expect(screen.getByText(/games in progress may be out of date/i)).toBeVisible();
      const row = screen.getByText(/19 actions/).closest('li');
      if (!row) throw new Error('Missing active game');
      fireEvent.click(within(row).getByRole('button', { name: 'Resume game' }));
      expect(mockNavigate.mock.calls).toEqual([['/game/still-live']]);
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
      });
      expect(screen.getAllByRole('button', { name: 'Resume game' })).toHaveLength(1);
      expect(screen.queryByText(/19 actions|games in progress may be out of date/i)).toBeNull();
      expect(gameApi.getUserGames).toHaveBeenCalledTimes(3);
    }
  );

  it('keeps a known Resume when the same active ID comes back with a damaged date beside a valid game', async () => {
    const active = createMockGame({
      id: 'clock-running',
      status: 'active',
      playerCount: 2,
      moveCount: 19,
    });
    const other = { ...active, id: 'another', moveCount: 7 };
    const errors = jest.spyOn(console, 'error').mockImplementation(() => {});
    try {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      (gameApi.getUserGames as jest.Mock)
        .mockResolvedValueOnce({ games: [active] })
        .mockResolvedValueOnce({ games: [other, { ...active, createdAt: null }] })
        .mockResolvedValueOnce({ games: [other] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      const refresh = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:my_games_changed'
      )?.[1];
      await act(async () => refresh());
      expect(errors).toHaveBeenCalledWith('Invalid rows in active lobby list');
      const resume = () => screen.getAllByRole('button', { name: 'Resume game' });
      expect(resume()).toHaveLength(2);
      expect(screen.getByText(/games in progress may be out of date/i)).toBeVisible();
      const known = screen.getByText(/19 actions/).closest('li');
      if (!known) throw new Error('Missing active game');
      fireEvent.click(within(known).getByRole('button'));
      expect(mockNavigate.mock.calls).toEqual([['/game/clock-running']]);
      await act(async () => refresh());
      expect(resume()).toHaveLength(1);
      expect(screen.queryByText(/19 actions/)).toBeNull();
    } finally {
      errors.mockRestore();
    }
  });

  it.each(['a public start', 'an active seat lookup'])(
    'offers Resume after %s when the personal notice was missed',
    async (source) => {
      const mine = createMockGame({ id: 'started', maxPlayers: 3, player2Id: 'test-user' });
      const open = createMockGame({ id: 'open' });
      const live = { ...mine, status: 'active', playerCount: 3, moveCount: 1 };
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [mine] });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [open] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      expect(screen.getByRole('button', { name: 'Return to game' })).toBeEnabled();
      const emit = (event: string) =>
        mockSocket.on.mock.calls.find(([name]) => event === name)?.[1]({ gameId: mine.id });
      (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({ games: [live] });
      if (source === 'an active seat lookup') {
        (gameApi.getGame as jest.Mock).mockResolvedValueOnce(live);
        await act(async () => emit('lobby:game_joined'));
      }
      await act(async () => emit('lobby:game_started'));
      expect(screen.queryByTestId('lobby-game-started')).toBeNull();
      expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();
      expect(mockNavigate).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: 'Resume game' }));
      expect(mockNavigate.mock.calls).toEqual([['/game/started']]);
      expect(gameApi.getUserGames).toHaveBeenCalledTimes(2);
      expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);
      expect(gameApi.getGames).toHaveBeenCalledTimes(1);
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
    }
  );

  it('retires waiting controls as soon as a private room starts, even across an older list reply', async () => {
    const room = createMockGame({
      id: 'starting',
      allowSpectators: false,
      maxPlayers: 3,
      player2Id: 'test-user',
    });
    const other = createMockGame({ id: 'other' });
    let finish!: () => void;
    (gameApi.getAvailableGames as jest.Mock)
      .mockResolvedValueOnce({ games: [other] })
      .mockResolvedValueOnce({ games: [other] });
    (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [room] }).mockReturnValueOnce(
      new Promise((resolve) => {
        finish = () => resolve({ games: [room] });
      })
    );
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
    const refresh = mockSocket.on.mock.calls.find(
      ([name]) => name === 'lobby:my_games_changed'
    )?.[1];
    expect(refresh).toBeDefined();
    (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
      games: [{ ...room, status: 'active', moveCount: 0, playerCount: 3 }],
    });
    await act(async () => {
      void refresh();
    });
    expect(screen.getByRole('button', { name: 'Resume game' })).toBeEnabled();
    expect(screen.queryByTestId('lobby-game-starting')).toBeNull();
    expect(screen.getByTestId('lobby-game-other')).toBeVisible();
    await act(async () => finish());
    expect(screen.queryByTestId('lobby-game-starting')).toBeNull();
    expect(screen.getByRole('button', { name: 'Resume game' })).toBeEnabled();
  });

  it('keeps both resume buttons usable despite damaged active resume metadata', async () => {
    const active = {
      status: 'active',
      playerCount: 2,
      moveCount: 0,
      createdAt: '2026-01-01T00:00:00Z',
    };
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [] });
    (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
      games: [
        createMockGame({
          ...active,
          id: 'damaged',
          playerCount: { seated: 2 },
          moveCount: { actions: 8 },
        }),
        createMockGame({ ...active, id: 'healthy' }),
      ],
    });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    const rows = screen
      .getAllByRole('listitem')
      .filter((row) => within(row).queryByRole('button', { name: 'Resume game' }));
    expect(rows).toHaveLength(2);
    expect(rows[0]).toHaveTextContent('? players · ? actions');
    expect(rows[1]).toHaveTextContent('2 players · 0 actions');
    expect(screen.queryByText(/Invalid Date|undefined|NaN/)).toBeNull();
    for (const row of rows)
      fireEvent.click(within(row).getByRole('button', { name: 'Resume game' }));
    expect(mockNavigate.mock.calls).toEqual([['/game/damaged'], ['/game/healthy']]);
    expect(gameApi.joinGame).not.toHaveBeenCalled();
  });

  it('keeps adjacent games playable when room card metadata contains an unreadable rating', async () => {
    const games = [
      createMockGame({ id: 'first' }),
      createMockGame({
        id: 'middle',
        player1: { id: 'guest', username: 'NewHost', rating: { value: 1500 } },
      }),
      createMockGame({ id: 'last' }),
    ];
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    const card = (id: string) => within(screen.getByTestId('lobby-game-' + id));
    expect(card('middle').getByText('?')).toBeVisible();
    for (const id of ['first', 'middle', 'last']) {
      expect(card(id).getByRole('button', { name: 'Join Game' })).toBeEnabled();
    }
    fireEvent.change(screen.getByPlaceholderText(/creator name or game ID/i), {
      target: { value: 'newhost' },
    });
    expect(card('middle').getByText(/NewHost/)).toBeVisible();
  });

  describe('private invite ownership', () => {
    const clipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
    const write = jest.fn<Promise<void>, [string]>();
    const url = window.location.origin + '/join/room-123';
    const button = /copy (the )?invite link/i;
    const copied = /link copied|copied!/i;

    function signIn(userId: string, version = 'initial') {
      localStorage.setItem('token', 'test.' + btoa(JSON.stringify({ userId })) + '.' + version);
    }

    beforeEach(() => {
      signIn('test-user');
      write.mockReset().mockResolvedValue(undefined);
      Object.defineProperty(navigator, 'clipboard', {
        configurable: true,
        value: { writeText: write },
      });
    });
    afterEach(() => {
      if (clipboard) Object.defineProperty(navigator, 'clipboard', clipboard);
      else Reflect.deleteProperty(navigator, 'clipboard');
      jest.useRealTimers();
    });

    async function lobby(player1Id = 'test-user') {
      const game = createMockGame({
        player1Id,
        player1: { id: 'test-user', username: 'Host' },
        allowSpectators: false,
        inviteCode: 'room-123',
      });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [] });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [game] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      expect(screen.getByTestId('lobby-game-game-1')).toBeVisible();
    }

    async function copy() {
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: button }));
      });
    }
    function hidden() {
      expect(screen.queryByRole('button', { name: button })).toBeNull();
      expect(screen.queryByRole('button', { name: copied })).toBeNull();
      expect(screen.queryByDisplayValue(url)).toBeNull();
    }

    // Storage can change before this tab receives a new profile or a storage event.
    it.each(['replacement', 'logout'])('blocks a stale copy on %s', async (when) => {
      await lobby();
      if (when === 'logout') localStorage.removeItem('token');
      else signIn('guest');
      await copy();
      expect(write).not.toHaveBeenCalled();
      hidden();

      // The same host can return before the two storage events reach the lobby.
      signIn('test-user', 'returned');
      fireEvent(window, new StorageEvent('storage', { key: 'token' }));
      expect(write).not.toHaveBeenCalled();
      await copy();
      expect(write.mock.calls).toEqual([[url]]);
    });

    it('still shares after a same-account renewal', async () => {
      await lobby();
      signIn('test-user', 'renewed');
      fireEvent(window, new StorageEvent('storage', { key: 'token' }));
      await copy();
      expect(write.mock.calls).toEqual([[url]]);
      expect(screen.getByRole('button', { name: copied })).toBeVisible();
    });

    it.each(['storage', 'visible', 'clear'])('withdraws a manual link on %s', async (when) => {
      write.mockRejectedValueOnce(new Error('denied'));
      await lobby();
      await copy();
      expect(screen.getByDisplayValue(url)).toBeVisible();
      if (when === 'clear') localStorage.clear();
      else signIn('guest');
      if (when === 'visible') fireEvent(document, new Event('visibilitychange'));
      else
        fireEvent(window, new StorageEvent('storage', { key: when === 'clear' ? null : 'token' }));
      hidden();
    });

    it('prevents copying an already selected link after sign-out', async () => {
      write.mockRejectedValueOnce(new Error('denied'));
      await lobby();
      await copy();
      const input = screen.getByDisplayValue(url);
      input.focus();
      localStorage.removeItem('token');
      expect(fireEvent.copy(input)).toBe(false);
      hidden();
    });

    it.each(['denied', 'granted', 'stalled'])(
      'hides a late clipboard result (%s)',
      async (when) => {
        jest.useFakeTimers();
        let resolve!: () => void;
        let reject!: () => void;
        write.mockReturnValueOnce(
          new Promise((ok, no) => {
            resolve = ok;
            reject = () => no(new Error('denied'));
          })
        );
        await lobby();
        await copy();
        expect(write.mock.calls).toEqual([[url]]);
        signIn('guest');
        await act(async () => {
          if (when === 'denied') reject();
          if (when === 'granted') resolve();
          await jest.advanceTimersByTimeAsync(1500);
        });
        hidden();
        expect(write).toHaveBeenCalledTimes(1);
      }
    );

    it('withholds a room whose host identifiers disagree', async () => {
      await lobby('someone-else');
      hidden();
    });
  });

  it('rejects a bad invitation format without hiding other rooms or Return to game', async () => {
    const own = (id: string, inviteCode: string) =>
      createMockGame({
        id,
        inviteCode,
        player1Id: 'test-user',
        player1: { id: 'test-user', username: 'Host' },
      });
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [] });
    (gameApi.getGames as jest.Mock).mockResolvedValueOnce({
      games: [own('invalid', 'host-only'), own('valid', 'Host-_09')],
    });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    const invalid = within(screen.getByTestId('lobby-game-invalid'));
    const valid = within(screen.getByTestId('lobby-game-valid'));
    expect(invalid.getByRole('button', { name: 'Return to game' })).toBeEnabled();
    expect(invalid.queryByRole('button', { name: 'Copy the invite link' })).toBeNull();
    expect(valid.getByRole('button', { name: 'Copy the invite link' })).toBeEnabled();
  });

  it.each([
    'waiting',
    'active',
    'rejected',
    'departed',
    'new failure',
    'new timeout',
    'lost reply',
    'signed out',
    'unmounted',
    'refused',
  ])(
    'rechecks a confirmed or uncertain late seat while its lobby is still open (%s)',
    async (outcome) => {
      jest.useFakeTimers();
      try {
        const room = createMockGame({ id: 'late', maxPlayers: outcome === 'waiting' ? 3 : 2 });
        const other = createMockGame({ id: 'other' });
        (gameApi.getAvailableGames as jest.Mock)
          .mockResolvedValueOnce({ games: [room, other] })
          .mockResolvedValueOnce({ games: [room, other] })
          .mockResolvedValue({ games: [other] });
        let confirm!: () => void;
        (gameApi.joinGame as jest.Mock).mockReturnValueOnce(
          new Promise((resolve, reject) => {
            confirm = () => {
              if (outcome === 'rejected') return reject(new Error('Closed'));
              if (outcome === 'refused') return reject({ response: { status: 409 } });
              if (['lost reply', 'signed out', 'unmounted'].includes(outcome)) {
                return reject({ code: 'ERR_NETWORK' });
              }
              resolve(room);
            };
          })
        );
        const seated = { ...room, player2Id: 'test-user', playerCount: 2 };
        const view = render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
        await act(async () => {});
        const join = (id: string) =>
          within(screen.getByTestId('lobby-game-' + id)).getByRole('button', { name: 'Join Game' });
        fireEvent.click(join('late'));
        await act(async () => {
          jest.advanceTimersByTime(30_000);
        });
        expect(screen.getByRole('alert')).toHaveTextContent(/confirm your seat/i);
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(2);
        expect(join('late')).toBeEnabled();

        if (outcome === 'departed' || outcome === 'unmounted') view.unmount();
        if (outcome === 'signed out') localStorage.removeItem('token');
        if (outcome === 'new failure') {
          (gameApi.joinGame as jest.Mock).mockRejectedValueOnce(new Error('Other room full'));
          await act(async () => {
            fireEvent.click(join('other'));
          });
          expect(screen.getByRole('alert')).toHaveTextContent('Other room full');
        }
        if (outcome === 'new timeout') {
          (gameApi.joinGame as jest.Mock).mockReturnValueOnce(new Promise(() => {}));
          fireEvent.click(join('other'));
          await act(async () => {
            jest.advanceTimersByTime(30_000);
          });
          expect(screen.getByRole('alert')).toHaveTextContent(/confirm your seat/i);
        }
        const before = (gameApi.getUserGames as jest.Mock).mock.calls.length;
        if (outcome === 'waiting') {
          (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [seated] });
        } else {
          (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
            games: [{ ...seated, status: 'active', moveCount: 0 }],
          });
        }
        // No socket event. The earlier timeout refresh completed before the seat committed.
        await act(async () => confirm());
        expect(mockNavigate).not.toHaveBeenCalled();
        expect((gameApi.joinGame as jest.Mock).mock.calls).toEqual(
          outcome.startsWith('new ')
            ? [
                ['late', 'test-user'],
                ['other', 'test-user'],
              ]
            : [['late', 'test-user']]
        );
        const recovered = !['rejected', 'departed', 'signed out', 'unmounted', 'refused'].includes(
          outcome
        );
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(before + Number(recovered));
        if (!recovered) return;
        if (outcome === 'new failure') {
          expect(screen.getByRole('alert')).toHaveTextContent('Other room full');
        } else if (outcome === 'new timeout' || outcome === 'lost reply') {
          expect(screen.getByRole('alert')).toHaveTextContent(/confirm your seat/i);
        } else {
          expect(screen.queryByText(/confirm your seat/i)).toBeNull();
        }
        const name = outcome === 'waiting' ? 'Return to game' : 'Resume game';
        fireEvent.click(screen.getByRole('button', { name }));
        expect(mockNavigate.mock.calls).toEqual([['/game/late']]);
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it.each([
    { player2Id: 'other' },
    { gameState: { aiOpponents: { count: 1 } } },
    { gameState: JSON.stringify({ aiOpponents: { count: 1 } }) },
    { gameState: { aiOpponents: { count: 2 } } },
  ])(
    'withdraws the host invite at capacity and restores it when a seat opens (case %#)',
    async (extra) => {
      const host = createMockGame({
        allowSpectators: false,
        player1Id: 'test-user',
        player1: { id: 'test-user', username: 'Host' },
        inviteCode: 'room-123',
      });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      (gameApi.getGames as jest.Mock)
        .mockResolvedValueOnce({ games: [{ ...host, ...extra }] })
        .mockResolvedValueOnce({ games: [host] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      const room = () => within(screen.getByTestId('lobby-game-' + host.id));
      const copy = /copy (the )?invite link/i;
      expect(room().getByText('2/2 players')).toBeVisible();
      expect(room().queryByRole('button', { name: copy })).toBeNull();
      expect(room().getByRole('button', { name: 'Return to game' })).toBeEnabled();
      expect(room().getByRole('button', { name: /Cancel|Leave game/ })).toBeEnabled();
      const changed = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:my_games_changed'
      )?.[1];
      await act(async () => changed());
      expect(room().getByRole('button', { name: copy })).toBeEnabled();
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
    }
  );

  it.each([
    ['Join Game', 'timeout'],
    ['Cancel', 'timeout'],
    ['Leave game', 'timeout'],
    ['Join Game', 'late 502'],
    ['Cancel', 'late 504'],
    ['Leave game', 'late network failure'],
    ['Leave game', 'changed account'],
    ['Cancel', 'late refusal'],
    ['Join Game', 'rejection'],
    ['Leave game', 'rejection'],
  ])(
    'keeps only the uncertain room paused during the %s recheck after %s',
    async (action, failure) => {
      jest.useFakeTimers();
      try {
        const joining = action === 'Join Game';
        const room = createMockGame({
          maxPlayers: 3,
          ...(action === 'Cancel' && {
            allowSpectators: false,
            player1Id: 'test-user',
            player1: { id: 'test-user', username: 'Host' },
            inviteCode: 'room-123',
          }),
          ...(action === 'Leave game' && { player2Id: 'test-user' }),
        });
        const neighbor = createMockGame({ id: 'other' });
        const publicList = { games: joining ? [room, neighbor] : [neighbor] };
        const ownList = { games: joining ? [] : [room] };
        (gameApi.getAvailableGames as jest.Mock).mockReset().mockResolvedValueOnce(publicList);
        (gameApi.getGames as jest.Mock).mockResolvedValueOnce(ownList);
        await act(async () => {
          render(
            <BrowserRouter>
              <LobbyPage />
            </BrowserRouter>
          );
        });
        const card = () => within(screen.getByTestId('lobby-game-' + room.id));
        const write = joining ? gameApi.joinGame : gameApi.leaveGame;
        let confirm!: () => void;
        if (failure !== 'rejection') {
          (write as jest.Mock).mockReturnValueOnce(
            new Promise((resolve, reject) => {
              confirm = () => {
                if (failure === 'late 502') return reject({ response: { status: 502 } });
                if (failure === 'late 504') return reject({ response: { status: 504 } });
                if (failure === 'late refusal') return reject({ response: { status: 403 } });
                if (failure === 'late network failure' || failure === 'changed account') {
                  return reject({ code: 'ECONNABORTED' });
                }
                resolve(room);
              };
            })
          );
        } else {
          (write as jest.Mock).mockRejectedValueOnce(new Error('Connection lost'));
        }
        // The first read may beat the write. A late success or lost reply
        // must also pause this card until the second read confirms it.
        const delayList = (value: unknown) => {
          let finish!: () => void;
          (gameApi.getAvailableGames as jest.Mock).mockReturnValueOnce(
            new Promise((resolve) => {
              finish = () => resolve(value);
            })
          );
          return () => act(async () => finish());
        };
        const paused = () => {
          expect(card().queryAllByRole('button')).toHaveLength(0);
          expect(card().getByRole('status')).toHaveTextContent('Updating seats');
          const other = within(screen.getByTestId('lobby-game-other'));
          expect(other.getByRole('button', { name: 'Join Game' })).toBeEnabled();
          expect(write).toHaveBeenCalledTimes(1);
          expect(mockNavigate).not.toHaveBeenCalled();
        };
        const first = delayList(publicList);
        (gameApi.getGames as jest.Mock).mockResolvedValueOnce(ownList);
        await act(async () => {
          fireEvent.click(card().getByRole('button', { name: action }));
        });
        if (failure !== 'rejection') await act(() => jest.advanceTimersByTimeAsync(30_000));
        expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(2);
        paused();
        await first();
        expect(card().getByRole('button', { name: action })).toBeEnabled();
        if (failure === 'rejection') return;
        if (failure === 'changed account' || failure === 'late refusal') {
          if (failure === 'changed account') {
            localStorage.setItem(
              'token',
              'header.' + btoa(JSON.stringify({ userId: 'other' })) + '.sig'
            );
          }
          await act(async () => confirm());
          expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(2);
          expect(gameApi.getGames).toHaveBeenCalledTimes(2);
          expect(write).toHaveBeenCalledTimes(1);
          expect(mockNavigate).not.toHaveBeenCalled();
          return;
        }

        const second = delayList({ games: [neighbor] });
        if (joining) {
          (gameApi.getGames as jest.Mock).mockResolvedValueOnce({
            games: [{ ...room, player2Id: 'test-user' }],
          });
        }
        await act(async () => confirm());
        paused();
        await second();
        if (joining) expect(card().getByRole('button', { name: 'Leave game' })).toBeEnabled();
        else expect(screen.queryByTestId('lobby-game-' + room.id)).toBeNull();
        expect(write).toHaveBeenCalledTimes(1);
        expect(mockNavigate).not.toHaveBeenCalled();
      } finally {
        jest.useRealTimers();
      }
    }
  );

  it('rechecks personal seats without a public broadcast and resumes an active game without joining', async () => {
    const waiting = createMockGame({
      allowSpectators: false,
      maxPlayers: 3,
      player2Id: 'test-user',
      inviteCode: 'host-_01',
    });
    const promoted = createMockGame({
      ...waiting,
      player1Id: 'test-user',
      player1: { id: 'test-user', username: 'Promoted' },
      player2Id: null,
    });
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
    (gameApi.getGames as jest.Mock)
      .mockResolvedValueOnce({ games: [waiting] })
      .mockResolvedValueOnce({ games: [promoted] })
      .mockResolvedValue({ games: [] });
    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );
    await screen.findByRole('button', { name: 'Return to game' });
    const refresh = mockSocket.on.mock.calls.find(
      ([name]) => name === 'lobby:my_games_changed'
    )?.[1];
    expect(refresh).toBeDefined();
    await act(async () => refresh());
    expect(await screen.findByRole('button', { name: 'Copy the invite link' })).toBeVisible();
    (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
      games: [{ ...promoted, status: 'active', moveCount: 4, createdAt: '2026-12-16T10:00:00Z' }],
    });
    await act(async () => refresh());
    fireEvent.click(await screen.findByRole('button', { name: /Resume game/i }));
    expect(screen.queryByRole('button', { name: 'Copy the invite link' })).toBeNull();
    expect(gameApi.getUserGames).toHaveBeenCalledWith(
      'test-user',
      expect.objectContaining({ status: 'active' }),
      'test-user'
    );
    expect(mockNavigate).toHaveBeenCalledWith('/game/game-1');
    expect(gameApi.joinGame).not.toHaveBeenCalled();
    expect(gameApi.leaveGame).not.toHaveBeenCalled();
  });

  it('lets an existing guest resume or leave a private waiting game without rejoining', async () => {
    const game = createMockGame({
      maxPlayers: 3,
      allowSpectators: false,
      player2Id: 'test-user',
      inviteCode: 'onlyH0st',
    });
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
    (gameApi.getGames as jest.Mock).mockResolvedValue({ games: [game] });
    (gameApi.leaveGame as jest.Mock).mockResolvedValue(undefined);
    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );
    fireEvent.click(await screen.findByRole('button', { name: 'Return to game' }));
    expect(mockNavigate).toHaveBeenCalledWith('/game/game-1');
    expect(screen.queryByRole('button', { name: 'Join Game' })).toBeNull();
    expect(screen.queryByRole('button', { name: /Copy the invite link/ })).toBeNull();
    fireEvent.click(screen.getByRole('button', { name: 'Leave game' }));
    await waitFor(() =>
      expect(gameApi.leaveGame).toHaveBeenCalledWith('game-1', 'waiting', 'test-user')
    );
  });

  describe('confirmed waiting room departures', () => {
    const open = createMockGame({ maxPlayers: 3 });
    const seated = { ...open, player2Id: 'test-user' };
    const neighbor = createMockGame({ id: 'other' });
    const card = () => within(screen.getByTestId('lobby-game-game-1'));

    async function leave(game: typeof open | typeof seated = seated) {
      let finish!: () => void;
      (gameApi.leaveGame as jest.Mock).mockReturnValueOnce(
        new Promise<void>((resolve) => {
          finish = resolve;
        })
      );
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [neighbor] });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [game] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      fireEvent.click(card().getByRole('button', { name: /Leave game|Cancel/ }));
      expect(card().getByText(/Leaving game/)).toBeVisible();
      return async () => {
        await act(async () => finish());
        expect(gameApi.leaveGame).toHaveBeenCalledTimes(1);
        expect(gameApi.joinGame).not.toHaveBeenCalled();
        expect(mockNavigate).not.toHaveBeenCalled();
      };
    }

    it.each(['early', 'pending', 'missing'])(
      'restores the public opening when the live notification is %s',
      async (timing) => {
        const finish = await leave();
        const joined = mockSocket.on.mock.calls.find(([name]) => name === 'lobby:game_joined')?.[1];
        let release!: () => void;
        if (timing !== 'missing') {
          const lookup = new Promise((resolve) => {
            release = () => resolve(timing === 'early' ? open : seated);
          });
          (gameApi.getGame as jest.Mock).mockReturnValueOnce(lookup);
          await act(async () => {
            void joined({ gameId: open.id, playerCount: 1 });
            if (timing === 'early') release();
          });
          expect(card().queryByRole('button', { name: /Watch/ })).toBeNull();
        }
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [neighbor, open] });
        await finish();
        if (timing === 'pending') await act(async () => release());
        expect(card().getByRole('button', { name: 'Join Game' })).toBeEnabled();
        expect(card().getByRole('button', { name: /Watch/ })).toBeEnabled();
        expect(card().queryByRole('button', { name: 'Return to game' })).toBeNull();
        expect(screen.getByTestId('lobby-game-other')).toBeVisible();
      }
    );

    it('ignores a list started before departure but accepts a later rejoin', async () => {
      const before = createMockGame({ maxPlayers: 4, player2Id: 'other', player3Id: 'test-user' });
      const after = { ...before, player3Id: null };
      const finish = await leave(before);
      const refresh = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:my_games_changed'
      )?.[1];
      let release!: () => void;
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [] });
      (gameApi.getGames as jest.Mock).mockReturnValueOnce(
        new Promise((resolve) => {
          release = () => resolve({ games: [before] });
        })
      );
      await act(async () => {
        void refresh();
      });
      expect(gameApi.getGames).toHaveBeenCalledTimes(2);
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [after] });
      await finish();
      await act(async () => release());
      expect(card().getByText('2/4 players')).toBeVisible();
      expect(card().getByRole('button', { name: /Watch/ })).toBeEnabled();
      expect(card().queryByRole('button', { name: 'Return to game' })).toBeNull();
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [] });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [before] });
      await act(async () => refresh());
      expect(card().getByText('3/4 players')).toBeVisible();
      expect(card().getByRole('button', { name: 'Return to game' })).toBeEnabled();
      expect(card().queryByRole('button', { name: /Watch/ })).toBeNull();
    });

    it('uses the current seat if another tab rejoined before the leave reply', async () => {
      const finish = await leave();
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [neighbor] });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [seated] });
      await finish();
      expect(card().getByRole('button', { name: 'Return to game' })).toBeEnabled();
      expect(card().queryByRole('button', { name: 'Join Game' })).toBeNull();
    });

    it.each(['joined', 'empty'])(
      'checks the current roster after a solo host cancels (%s)',
      async (outcome) => {
        const finish = await leave({
          ...open,
          player1: { ...open.player1, id: 'test-user' },
          player1Id: 'test-user',
          player2Id: null,
        });
        if (outcome === 'joined') {
          const joined = mockSocket.on.mock.calls.find(
            ([name]) => name === 'lobby:game_joined'
          )?.[1];
          (gameApi.getGame as jest.Mock).mockResolvedValueOnce(open);
          await act(async () => joined({ gameId: open.id, playerCount: 1 }));
          expect(card().queryByRole('button', { name: /Watch/ })).toBeNull();
        }
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({
          games: outcome === 'joined' ? [neighbor, open] : [neighbor],
        });
        await finish();
        if (outcome === 'joined') {
          expect(card().getByRole('button', { name: 'Join Game' })).toBeEnabled();
          expect(card().getByRole('button', { name: /Watch/ })).toBeEnabled();
          expect(card().queryByRole('button', { name: 'Cancel' })).toBeNull();
        } else {
          expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
        }
        expect(screen.getByTestId('lobby-game-other')).toBeVisible();
      }
    );

    it.each(['private', 'signed out'])('skips public rediscovery for %s', async (mode) => {
      const finish = await leave({ ...seated, allowSpectators: mode !== 'private' });
      if (mode === 'signed out') localStorage.removeItem('token');
      await finish();
      expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
      expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);
      expect(gameApi.getGames).toHaveBeenCalledTimes(1);
    });
  });

  it('finds an older public game without sending the search text or rereading other lists', async () => {
    const games = Array.from({ length: 20 }, (_, i) => createMockGame({ id: 'recent-' + i }));
    games.push(
      createMockGame({
        id: 'older',
        boardType: 'hex8',
        maxPlayers: 3,
        player1: { id: 'rowan', username: 'Rowan' },
      })
    );
    (gameApi.getAvailableGames as jest.Mock).mockImplementationOnce(({ limit = 20 }) =>
      Promise.resolve({ games: games.slice(0, limit) })
    );
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    fireEvent.change(screen.getByLabelText('Board Type'), { target: { value: 'hex8' } });
    fireEvent.change(screen.getByLabelText('Players'), { target: { value: '3' } });
    fireEvent.change(screen.getByLabelText('Search'), { target: { value: 'rowan' } });
    const found = within(screen.getByTestId('lobby-game-older'));
    expect(found.getByRole('button', { name: 'Join Game' })).toBeEnabled();
    expect(screen.queryByText(/newest 100 public games/)).toBeNull();
    expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);
    expect(gameApi.getGames).toHaveBeenCalledTimes(1);
    expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
    expect(gameApi.joinGame).not.toHaveBeenCalled();
  });

  it('scopes an empty search to the loaded public games when discovery hits its limit', async () => {
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({
      games: Array.from({ length: 100 }, (_, i) => createMockGame({ id: 'public-' + i })),
    });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    fireEvent.change(screen.getByLabelText('Search'), { target: { value: 'another host' } });
    expect(screen.getByText('0 games shown')).toBeVisible();
    expect(screen.getByText('No matches in the loaded games')).toBeVisible();
    expect(screen.getByText(/newest 100 public games/)).toBeVisible();
    expect(
      screen.queryByText(/No games match your filters|waiting rooms may be missing/i)
    ).toBeNull();
    expect(screen.getByRole('button', { name: 'Clear Filters' })).toBeEnabled();
  });

  describe('waiting room seat conflicts', () => {
    const viewer = { id: 'test-user', username: 'Viewer' };
    const other = { id: 'other', username: 'Other' };
    const card = () => within(screen.getByTestId('lobby-game-game-1'));
    async function openLobby() {
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
    }

    describe('invite-only lobby card', () => {
      const privateRoom = createMockGame({
        allowSpectators: false,
        inviteCode: 'onlyH0st',
        maxPlayers: 3,
      });
      const neighbor = createMockGame({ id: 'other' });

      it.each(['list', 'announcement', 'seat lookup', 'full room'])(
        'withdraws public actions on a private %s and recovers a confirmed seat',
        async (source) => {
          const live = source === 'announcement' || source === 'seat lookup';
          const before = {
            ...privateRoom,
            allowSpectators: live,
            ...(source === 'full room' && { player2Id: 'p2', player3Id: 'p3' }),
          };
          (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({
            games: [before, neighbor],
          });
          await openLobby();
          if (live) {
            const join = card().getByRole('button', { name: 'Join Game' });
            join.focus();
            const created = source === 'announcement';
            const event = created ? 'lobby:game_created' : 'lobby:game_joined';
            const notify = mockSocket.on.mock.calls.find(([name]) => name === event)?.[1];
            if (!created) (gameApi.getGame as jest.Mock).mockResolvedValueOnce(privateRoom);
            await act(async () => {
              await notify(created ? privateRoom : { gameId: privateRoom.id, playerCount: 1 });
            });
            expect(join).not.toBeInTheDocument();
          }
          expect(
            card().queryAllByRole('button', {
              name: /Join Game|Game Full|Watch|Return|Leave|Cancel|Copy/i,
            })
          ).toHaveLength(0);
          expect(card().getByRole('status')).toHaveTextContent(/invitation link/i);
          if (live) expect(card().getByRole('status')).toHaveFocus();
          expect(
            within(screen.getByTestId('lobby-game-other')).getByRole('button', {
              name: 'Join Game',
            })
          ).toBeEnabled();
          (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [neighbor] });
          (gameApi.getGames as jest.Mock).mockResolvedValueOnce({
            games: [{ ...privateRoom, player2Id: viewer.id }],
          });
          await act(async () => {
            fireEvent.click(card().getByRole('button', { name: 'Refresh games' }));
          });
          expect(card().getByRole('button', { name: 'Return to game' })).toBeEnabled();
          expect(card().getByRole('button', { name: 'Leave game' })).toBeEnabled();
          expect(gameApi.joinGame).not.toHaveBeenCalled();
          expect(gameApi.leaveGame).not.toHaveBeenCalled();
          expect(mockNavigate).not.toHaveBeenCalled();
        }
      );

      it.each(['host', 'guest'])(
        'keeps an existing private %s seat on a live confirmation',
        async (role) => {
          (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [neighbor] });
          await openLobby();
          const occupant =
            role === 'host' ? { player1: viewer, player1Id: viewer.id } : { player2Id: viewer.id };
          const created = mockSocket.on.mock.calls.find(
            ([name]) => name === 'lobby:game_created'
          )?.[1];
          act(() => {
            created({ ...privateRoom, ...occupant });
          });
          expect(card().getByRole('button', { name: 'Return to game' })).toBeEnabled();
          expect(
            card().getByRole('button', { name: role === 'host' ? 'Cancel' : 'Leave game' })
          ).toBeEnabled();
          expect(card().queryAllByRole('button', { name: /copy.*invite link/i })).toHaveLength(
            role === 'host' ? 1 : 0
          );
        }
      );
    });

    it.each([
      { player1Id: null, player1: viewer },
      { player2Id: null, player2: viewer },
      { player3Id: null, player3: viewer },
      { player4Id: null, player4: viewer },
      { player1Id: other.id, player1: viewer },
      { player1Id: viewer.id, player1: other },
      { player2Id: viewer.id, player2: other },
      { player3Id: other.id, player3: viewer },
      { player4Id: viewer.id, player4: other },
      { player1: viewer, player2Id: viewer.id },
      { maxPlayers: 2, player3Id: viewer.id },
      { maxPlayers: 3, player4: viewer },
      { maxPlayers: 3, player1: viewer, player4Id: other.id },
    ])('offers only a refresh for conflicting seat IDs (case %#)', async (conflict) => {
      const room = createMockGame({ maxPlayers: 4, inviteCode: 'room-123', ...conflict });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
        games: [createMockGame({ id: 'healthy' })],
      });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [room] });
      await openLobby();

      expect(
        card().queryAllByRole('button', { name: /Join Game|Watch|Return|Leave|Cancel|Copy/i })
      ).toHaveLength(0);
      expect(card().getByRole('status')).toHaveTextContent(/confirm the players/i);
      const neighbor = within(screen.getByTestId('lobby-game-healthy'));
      expect(neighbor.getByRole('button', { name: 'Join Game' })).toBeEnabled();
      let confirm!: () => void;
      (gameApi.getGames as jest.Mock).mockReturnValueOnce(
        new Promise((resolve) => {
          // Older hosts can omit the ID and send only the profile.
          confirm = () =>
            resolve({
              games: [createMockGame({ maxPlayers: 4, player4Id: undefined, player4: viewer })],
            });
        })
      );
      const refresh = card().getByRole('button', { name: 'Refresh games' });
      refresh.focus();
      await act(async () => {
        fireEvent.click(refresh);
      });
      expect(card().getByRole('status')).toHaveTextContent('Updating seats');
      expect(card().queryByRole('button')).toBeNull();
      expect(neighbor.getByRole('button', { name: 'Join Game' })).toBeEnabled();
      await act(async () => confirm());
      expect(card().getByRole('button', { name: 'Return to game' })).toBeEnabled();
      expect(card().getByRole('button', { name: 'Return to game' })).toHaveFocus();
      expect(card().getByRole('button', { name: 'Leave game' })).toBeEnabled();
      expect(card().getByText('2/4 players')).toBeVisible();
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it.each(['focused', 'moved', 'unfocused'])(
      'keeps focus with a refreshed seat that moves to games in progress (%s)',
      async (focus) => {
        const conflict = createMockGame({ player3Id: viewer.id });
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
          games: [createMockGame({ id: 'healthy' })],
        });
        (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [conflict] });
        await openLobby();
        const active = createMockGame({ status: 'active', player2Id: viewer.id, moveCount: 19 });
        let finish!: () => void;
        (gameApi.getUserGames as jest.Mock).mockReturnValueOnce(
          new Promise((resolve) => {
            finish = () => resolve({ games: [{ ...active, id: 'earlier' }, active] });
          })
        );
        const refresh = card().getByRole('button', { name: 'Refresh games' });
        if (focus !== 'unfocused') refresh.focus();
        await act(async () => {
          fireEvent.click(refresh);
        });
        expect(card().getByRole('status')).toHaveTextContent('Updating seats');
        const join = screen.getByRole('button', { name: 'Join Game' });
        if (focus === 'moved') join.focus();
        await act(async () => finish());
        const resume = screen.getAllByRole('button', { name: 'Resume game' });
        expect(resume).toHaveLength(2);
        expect(mockNavigate).not.toHaveBeenCalled();
        expect(gameApi.joinGame).not.toHaveBeenCalled();
        expect(gameApi.leaveGame).not.toHaveBeenCalled();
        if (focus === 'focused') {
          expect(resume[1]).toHaveFocus();
          fireEvent.click(resume[1]);
          expect(mockNavigate).toHaveBeenCalledWith('/game/game-1');
        } else {
          expect(focus === 'moved' ? join : document.body).toHaveFocus();
        }
      }
    );

    it('can retry the same conflict without focusing a later unsolicited start', async () => {
      const conflict = createMockGame({ player3Id: viewer.id });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      (gameApi.getGames as jest.Mock)
        .mockResolvedValueOnce({ games: [conflict] })
        .mockResolvedValueOnce({ games: [conflict] });
      await openLobby();
      const refresh = () => card().getByRole('button', { name: 'Refresh games' });
      refresh().focus();
      await act(async () => {
        fireEvent.click(refresh());
      });
      expect(refresh()).toHaveFocus();
      await act(async () => {
        fireEvent.click(refresh());
      });
      expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
      (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
        games: [createMockGame({ status: 'active', player2Id: viewer.id })],
      });
      const notify = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:my_games_changed'
      )?.[1];
      await act(async () => notify());
      expect(screen.getByRole('button', { name: 'Resume game' })).not.toHaveFocus();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it.each([
      { allowSpectators: true },
      { allowSpectators: false },
      { player2Id: undefined },
      { player2Id: 'other' },
    ])('asks for confirmation when a personal room omits the viewer (case %#)', async (fields) => {
      const room = createMockGame(fields);
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
        games: [createMockGame({ id: 'neighbor' })],
      });
      (gameApi.getGames as jest.Mock)
        .mockResolvedValueOnce({ games: [room] })
        .mockResolvedValueOnce({ games: [{ ...room, player2Id: undefined, player2: viewer }] });
      await openLobby();
      expect(
        card().queryAllByRole('button', { name: /Join|Watch|Leave|Return|Cancel|Copy|Full/i })
      ).toHaveLength(0);
      expect(card().getByRole('status')).toHaveTextContent(/confirm the players/i);
      const neighbor = within(screen.getByTestId('lobby-game-neighbor'));
      expect(neighbor.getByRole('button', { name: 'Join Game' })).toBeEnabled();
      const retry = card().getByRole('button', { name: 'Refresh games' });
      retry.focus();
      await act(async () => {
        fireEvent.click(retry);
      });
      expect(card().getByRole('button', { name: 'Return to game' })).toHaveFocus();
      expect(card().getByRole('button', { name: 'Leave game' })).toBeEnabled();
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
    });

    it('does not turn a personal room into a public spectator result', async () => {
      const live = createMockGame({ status: 'active', player2Id: 'other' });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
        games: [{ ...live, id: 'watchable' }],
      });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [live] });
      await openLobby();
      fireEvent.click(screen.getByLabelText('Show games in progress'));
      expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
      expect(screen.getByRole('button', { name: /Watch/ })).toBeEnabled();
    });

    it('accepts a new public seat update after a personal room omits the viewer', async () => {
      const room = createMockGame({ maxPlayers: 3 });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [room] });
      await openLobby();
      expect(card().queryByRole('button', { name: 'Join Game' })).toBeNull();
      const joined = mockSocket.on.mock.calls.find(([event]) => event === 'lobby:game_joined')?.[1];
      (gameApi.getGame as jest.Mock).mockResolvedValueOnce({ ...room, player2Id: 'other' });
      await act(async () => joined({ gameId: room.id, playerCount: 2 }));
      expect(card().getByRole('button', { name: 'Join Game' })).toBeEnabled();
      expect(card().getByText('2/3 players')).toBeVisible();
    });

    describe('conflicting discovery rows', () => {
      const open = createMockGame({ maxPlayers: 3, isRated: false });
      const taken = { ...open, player2Id: viewer.id };
      const neighbor = createMockGame({ id: 'neighbor' });

      it.each([
        [taken, open],
        [open, taken],
        [{ ...open, isRated: true }, open],
        [{ ...open, isRated: undefined }, open],
        [{ ...open, allowSpectators: false }, open],
        [{ ...open, status: 'active' }, open],
        [{ ...open, boardType: 'hex8' }, open],
        [{ ...open, timeControl: { ...open.timeControl, increment: 30 } }, open],
        [open, { ...open, maxPlayers: 7 }],
        [open, { ...open, player2Id: other.id }, open],
      ])('withholds only the disputed room until a clean refresh (case %#)', async (...rows) => {
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({
          games: [neighbor, ...rows],
        });
        await openLobby();
        expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
        expect(screen.getByText(/waiting rooms may be missing/i)).toBeVisible();
        expect(
          within(screen.getByTestId('lobby-game-neighbor')).getByRole('button', {
            name: 'Join Game',
          })
        ).toBeEnabled();
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [neighbor, open] });
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
        });
        expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
        expect(card().getByRole('button', { name: 'Join Game' })).toBeEnabled();
        expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(2);
        expect(gameApi.joinGame).not.toHaveBeenCalled();
        expect(gameApi.leaveGame).not.toHaveBeenCalled();
        expect(mockNavigate).not.toHaveBeenCalled();
      });

      it('accepts matching seats once across display name and profile changes', async () => {
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({
          games: [{ ...open, player1: undefined }, open],
        });
        await openLobby();
        expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();
        expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
      });

      it.each(['personal list', 'live update'])(
        'accepts a seat confirmed by a %s despite older conflicts',
        async (source) => {
          const games = [open, { ...open, isRated: true }];
          let finish!: () => void;
          (gameApi.getAvailableGames as jest.Mock).mockReturnValueOnce(
            new Promise((resolve) => {
              finish = () => resolve({ games });
            })
          );
          if (source === 'personal list')
            (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [taken] });
          await openLobby();
          if (source === 'live update') {
            const created = mockSocket.on.mock.calls.find(
              ([name]) => name === 'lobby:game_created'
            )?.[1];
            act(() => {
              created(taken);
            });
          }
          await act(async () => finish());
          expect(card().getByRole('button', { name: 'Return to game' })).toBeEnabled();
          expect(card().getByRole('button', { name: 'Leave game' })).toBeEnabled();
          expect(screen.queryByRole('button', { name: 'Join Game' })).toBeNull();
          expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
        }
      );
    });

    it.each([
      'shifted',
      'count changed',
      'same page',
      'different invite',
      'unreadable',
      'same seats',
      'live lookup',
    ])('checks a repeated personal seat before offering a room action (%s)', async (scenario) => {
      const host = createMockGame({ player1: viewer, maxPlayers: 3, inviteCode: 'room-123' });
      const occupied = { ...host, player2Id: other.id };
      const repeated =
        scenario === 'same seats'
          ? { ...host, player1: null }
          : scenario === 'different invite'
            ? { ...host, inviteCode: 'room-456' }
            : scenario === 'unreadable'
              ? { ...host, player1: other }
              : occupied;
      const others = Array.from({ length: 19 }, (_, i) =>
        createMockGame({ id: 'mine-' + i, player2Id: viewer.id })
      );
      // A stale public offer cannot win when the personal list disagrees with itself.
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [createMockGame()] });
      const own = gameApi.getGames as jest.Mock;
      if (scenario === 'same page') {
        own.mockResolvedValueOnce({
          games: [occupied, ...others.slice(0, 1), host],
          page: 1,
          totalPages: 1,
          total: 3,
        });
        await openLobby();
      } else {
        let finish!: () => void;
        own
          .mockResolvedValueOnce({ games: [...others, host], page: 1, totalPages: 2, total: 21 })
          .mockReturnValueOnce(
            new Promise((resolve) => {
              finish = () =>
                resolve({
                  games: [repeated],
                  page: 2,
                  totalPages: 2,
                  total: scenario === 'count changed' ? 22 : 21,
                });
            })
          );
        await openLobby();
        expect(own).toHaveBeenCalledTimes(2);
        if (scenario === 'live lookup') {
          (gameApi.getGame as jest.Mock).mockResolvedValueOnce(occupied);
          const joined = mockSocket.on.mock.calls.find(([key]) => key === 'lobby:game_joined')?.[1];
          await act(async () => joined({ gameId: host.id }));
        }
        await act(async () => finish());
      }
      expect(screen.getByText(/waiting rooms may be missing/i)).toBeVisible();
      expect(
        within(screen.getByTestId('lobby-game-mine-0')).getByRole('button', {
          name: 'Return to game',
        })
      ).toBeEnabled();
      if (scenario === 'same seats') {
        expect(card().getByRole('button', { name: 'Cancel' })).toBeEnabled();
        expect(card().getByRole('button', { name: /^Copy (the )?invite link$/i })).toBeEnabled();
      } else if (scenario === 'live lookup') {
        expect(card().getByRole('button', { name: 'Leave game' })).toBeEnabled();
        expect(card().queryByRole('button', { name: 'Cancel' })).toBeNull();
      } else {
        expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
        own.mockResolvedValueOnce({ games: [occupied], page: 1, totalPages: 1, total: 1 });
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
        });
        expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
        expect(card().getByRole('button', { name: 'Leave game' })).toBeEnabled();
      }
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it.each(['changed total', 'shifted offset', 'overlap', 'lost page', 'new lookup'])(
      'keeps only confirmed actions after rejecting a personal page (%s)',
      async (scenario) => {
        const offer = createMockGame({ maxPlayers: 3 });
        const mine = { ...offer, player2Id: viewer.id };
        const first = Array.from({ length: 20 }, (_, i) =>
          createMockGame({ id: 'held-' + i, player2Id: viewer.id })
        );
        const own = gameApi.getGames as jest.Mock;
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
          games: [offer, createMockGame({ id: 'other' })],
        });
        let finish!: () => void;
        own
          .mockResolvedValueOnce({ games: first, page: 1, total: 22, totalPages: 2 })
          .mockReturnValueOnce(
            new Promise((resolve, reject) => {
              finish = () => {
                if (scenario === 'lost page') return reject(new Error('offline'));
                const neighbor =
                  scenario === 'overlap'
                    ? first[19]
                    : { ...mine, id: 'private', allowSpectators: false };
                resolve({
                  games: [mine, neighbor],
                  page: scenario === 'shifted offset' ? 3 : 2,
                  total: scenario === 'shifted offset' || scenario === 'overlap' ? 22 : 23,
                  totalPages: 2,
                });
              };
            })
          );
        await openLobby();
        expect(own).toHaveBeenCalledTimes(2);
        if (scenario === 'new lookup') {
          (gameApi.getGame as jest.Mock).mockResolvedValueOnce({ ...offer, player2Id: 'guest' });
          const joined = mockSocket.on.mock.calls.find(
            ([event]) => event === 'lobby:game_joined'
          )?.[1];
          await act(async () => joined({ gameId: offer.id }));
        }
        await act(async () => finish());
        expect(screen.getByText(/waiting rooms may be missing/i)).toBeVisible();
        expect(screen.queryByTestId('lobby-game-private')).toBeNull();
        expect(
          within(screen.getByTestId('lobby-game-other')).getByRole('button', { name: 'Join Game' })
        ).toBeEnabled();
        expect(
          within(screen.getByTestId('lobby-game-held-0')).getByRole('button', {
            name: 'Return to game',
          })
        ).toBeEnabled();
        if (scenario === 'lost page' || scenario === 'new lookup') {
          expect(card().getByRole('button', { name: 'Join Game' })).toBeEnabled();
          if (scenario === 'new lookup') expect(card().getByText('2/3 players')).toBeVisible();
        } else {
          expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
          own.mockResolvedValueOnce({ games: [mine], total: 1, page: 1, totalPages: 1 });
          await act(async () => {
            fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
          });
          expect(card().getByRole('button', { name: 'Return to game' })).toBeEnabled();
          expect(card().queryByRole('button', { name: 'Join Game' })).toBeNull();
          expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
        }
        expect(gameApi.joinGame).not.toHaveBeenCalled();
        expect(gameApi.leaveGame).not.toHaveBeenCalled();
        expect(mockNavigate).not.toHaveBeenCalled();
      }
    );

    it('withdraws a stale seat on a conflicting lookup and recovers from an ID-only host', async () => {
      const game = createMockGame({ maxPlayers: 3, player2Id: viewer.id });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [game] });
      await openLobby();
      expect(card().getByRole('button', { name: 'Leave game' })).toBeEnabled();
      const joined = mockSocket.on.mock.calls.find(([event]) => event === 'lobby:game_joined')?.[1];
      const refresh = async (next: unknown) => {
        (gameApi.getGame as jest.Mock).mockResolvedValueOnce(next);
        await act(async () => joined({ gameId: game.id, playerCount: 1 }));
      };
      await refresh({ ...game, player2: other });
      expect(card().queryByRole('button', { name: 'Leave game' })).toBeNull();
      expect(card().getByRole('status')).toHaveTextContent(/confirm the players/i);
      await refresh({ ...game, player1Id: viewer.id, player1: null, player2Id: null });
      expect(card().getByRole('button', { name: 'Cancel' })).toBeEnabled();
      expect(card().getByText('1/3 players')).toBeVisible();
    });
  });

  it('offers Refresh instead of an empty lobby when the private seat count is ahead of the list', async () => {
    const room = createMockGame({ player2Id: 'test-user', allowSpectators: false });
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
    (gameApi.getGames as jest.Mock)
      .mockResolvedValueOnce({ games: [], total: 1, page: 1, totalPages: 1 })
      .mockResolvedValueOnce({ games: [room], total: 1, page: 1, totalPages: 1 });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    expect(screen.getByText(/waiting rooms may be missing/i)).toBeVisible();
    expect(
      screen.queryAllByText(/No games available|0 games available|Be the first/i)
    ).toHaveLength(0);
    expect(gameApi.getGames).toHaveBeenCalledTimes(1);
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
    });
    expect(screen.getByRole('button', { name: 'Return to game' })).toBeEnabled();
    expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
    expect(gameApi.getGames).toHaveBeenCalledTimes(2);
    expect(gameApi.joinGame).not.toHaveBeenCalled();
    expect(gameApi.leaveGame).not.toHaveBeenCalled();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it('offers list recovery instead of an empty lobby after a lost seat update', async () => {
    const room = createMockGame({ maxPlayers: 3 });
    (gameApi.getAvailableGames as jest.Mock)
      .mockResolvedValueOnce({ games: [room] })
      .mockResolvedValueOnce({ games: [] });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();
    const joined = mockSocket.on.mock.calls.find(([name]) => name === 'lobby:game_joined')?.[1];
    (gameApi.getGame as jest.Mock).mockRejectedValueOnce(new Error('private server detail'));
    await act(async () => joined({ gameId: room.id, playerCount: 2 }));

    expect(screen.queryByTestId('lobby-game-game-1')).toBeNull();
    expect(
      screen.queryAllByText(/No games available|0 games available|Be the first/i)
    ).toHaveLength(0);
    expect(screen.queryByText(/private server detail/)).toBeNull();
    expect(screen.getByText(/waiting rooms may be missing/i)).toBeVisible();
    expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);

    // The player joined elsewhere. Retry discovery, never the mutation.
    (gameApi.getGames as jest.Mock).mockResolvedValueOnce({
      games: [{ ...room, player2Id: 'test-user' }],
    });
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
    });
    expect(screen.getByRole('button', { name: 'Return to game' })).toBeEnabled();
    expect(screen.queryByText(/waiting rooms may be missing/i)).toBeNull();
    expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(2);
    expect(gameApi.joinGame).not.toHaveBeenCalled();
    expect(gameApi.leaveGame).not.toHaveBeenCalled();
    expect(mockNavigate).not.toHaveBeenCalled();
  });

  it.each(['host', 'member', 'visitor'])(
    'pauses only the stale %s card until a seat notification is resolved',
    async (role) => {
      const viewer = 'test-user';
      const game = createMockGame({
        maxPlayers: 3,
        ...(role === 'host' && {
          player1Id: viewer,
          player1: { id: viewer, username: 'Host' },
          inviteCode: 'room-123',
        }),
        ...(role === 'member' && { player2Id: viewer }),
      });
      const neighbor = createMockGame({ id: 'other' });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
        games: role === 'visitor' ? [game, neighbor] : [neighbor],
      });
      if (role !== 'visitor') {
        (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [game] });
      }
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      const card = () => within(screen.getByTestId('lobby-game-' + game.id));
      const before =
        role === 'host'
          ? /copy (the )?invite link/i
          : role === 'member'
            ? 'Leave game'
            : 'Join Game';
      expect(card().getByRole('button', { name: before })).toBeEnabled();
      let finish!: (room: unknown) => void;
      (gameApi.getGame as jest.Mock).mockReturnValueOnce(
        new Promise((resolve) => {
          finish = resolve;
        })
      );
      const joined = mockSocket.on.mock.calls.find(([name]) => name === 'lobby:game_joined')?.[1];
      act(() => {
        joined({ gameId: game.id, playerCount: 2 });
      });
      expect(card().queryAllByRole('button')).toHaveLength(0);
      expect(card().getByRole('status')).toHaveTextContent('Updating seats');
      expect(
        within(screen.getByTestId('lobby-game-other')).getByRole('button', { name: 'Join Game' })
      ).toBeEnabled();

      await act(async () =>
        finish(
          createMockGame({
            maxPlayers: 3,
            player2Id: role === 'visitor' ? viewer : 'next',
          })
        )
      );
      expect(card().queryByRole('status')).toBeNull();
      expect(
        card().getByRole('button', { name: role === 'visitor' ? 'Leave game' : 'Join Game' })
      ).toBeEnabled();
      expect(card().queryByRole('button', { name: /copy (the )?invite link/i })).toBeNull();
      expect(gameApi.getGame).toHaveBeenCalledTimes(1);
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
    }
  );

  it.each(['host', 'guest', 'socket guest'])(
    'pauses your public seats on a personal change until a newer reply (%s)',
    async (role) => {
      const viewer = 'test-user';
      const own = createMockGame({
        maxPlayers: 3,
        ...(role === 'host'
          ? { player1: { id: viewer, username: 'Host' }, inviteCode: 'room-123' }
          : { player2Id: viewer }),
      });
      const other = createMockGame({ id: 'neighbor' });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [other] });
      if (role !== 'socket guest')
        (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [own] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      const joined = mockSocket.on.mock.calls.find(([event]) => event === 'lobby:game_joined')?.[1];
      const changed = mockSocket.on.mock.calls.find(
        ([event]) => event === 'lobby:my_games_changed'
      )?.[1];
      const card = () => within(screen.getByTestId('lobby-game-game-1'));
      if (role === 'socket guest') {
        (gameApi.getGame as jest.Mock).mockResolvedValueOnce(own);
        await act(async () => joined({ gameId: own.id, playerCount: 2 }));
      }
      const action = role === 'host' ? 'Cancel' : 'Leave game';
      expect(card().getByRole('button', { name: action })).toBeEnabled();
      if (role === 'host')
        expect(card().getByRole('button', { name: /copy.*invite/i })).toBeEnabled();
      let finish!: () => void;
      (gameApi.getGames as jest.Mock).mockReturnValueOnce(
        new Promise((resolve) => {
          finish = () => resolve({ games: [own] });
        })
      );
      await act(async () => {
        void changed();
      });
      expect(card().queryAllByRole('button')).toHaveLength(0);
      expect(card().getByRole('status')).toHaveTextContent('Updating seats');
      expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();

      // A newer seat lookup can restore the correct actions before the old list arrives.
      const updated = { ...own, player2Id: role === 'host' ? 'other' : null };
      (gameApi.getGame as jest.Mock).mockResolvedValueOnce(updated);
      await act(async () => joined({ gameId: own.id, playerCount: role === 'host' ? 2 : 1 }));
      const next = role === 'host' ? 'Leave game' : 'Join Game';
      expect(card().getByRole('button', { name: next })).toBeEnabled();
      await act(async () => finish());
      expect(card().getByRole('button', { name: next })).toBeEnabled();
      expect(card().queryByRole('button', { name: action })).toBeNull();
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
    }
  );

  it('withdraws private invites while a personal change is being checked', async () => {
    const own = createMockGame({
      allowSpectators: false,
      player1Id: 'test-user',
      player1: { id: 'test-user', username: 'Host' },
      inviteCode: 'room-123',
    });
    const other = createMockGame({ id: 'public' });
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [other] });
    (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [own] });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    const card = () => within(screen.getByTestId('lobby-game-game-1'));
    const copy = /copy (the )?invite link/i;
    expect(card().getByRole('button', { name: copy })).toBeEnabled();
    let finish!: () => void;
    (gameApi.getGames as jest.Mock).mockReturnValueOnce(
      new Promise((resolve) => {
        finish = () => resolve({ games: [] });
      })
    );
    const changed = mockSocket.on.mock.calls.find(
      ([name]) => name === 'lobby:my_games_changed'
    )?.[1];
    await act(async () => {
      void changed();
    });
    expect(card().queryAllByRole('button')).toHaveLength(0);
    expect(card().getByRole('status')).toHaveTextContent('Updating seats');
    expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();

    // Only the last refresh can restore the invitation.
    (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [own] });
    await act(async () => changed());
    await act(async () => finish());
    expect(card().getByRole('button', { name: copy })).toBeEnabled();
    expect(gameApi.getGame).not.toHaveBeenCalled();
  });

  it.each(['private guest', 'public host'])(
    'recovers a missed start for a %s on the first lobby subscription without any transport error',
    async (role) => {
      const own = createMockGame({
        id: 'mine',
        allowSpectators: role === 'public host',
        ...(role === 'private guest'
          ? { player2Id: 'test-user' }
          : { player1: { id: 'test-user', username: 'Host' }, inviteCode: 'invite99' }),
      });
      const neighbor = createMockGame({ id: 'neighbor' });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [neighbor] });
      (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [own] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      const mine = () => within(screen.getByTestId('lobby-game-mine'));
      const action = role === 'private guest' ? 'Leave game' : 'Cancel';
      expect(mine().getByRole('button', { name: action })).toBeEnabled();
      // No disconnect or failed handshake. The game starts after HTTP but
      // before the first subscribe. The server does not replay the event.
      let finish!: () => void;
      (gameApi.getUserGames as jest.Mock).mockReturnValueOnce(
        new Promise((done) => {
          finish = () =>
            done({ games: [{ ...own, status: 'active', playerCount: 2, moveCount: 1 }] });
        })
      );
      const connected = mockSocket.on.mock.calls.find(([name]) => name === 'connect')?.[1];
      await act(async () => {
        connected();
      });
      expect(mockSocket.emit).toHaveBeenCalledWith('lobby:subscribe');
      expect(mine().queryAllByRole('button')).toHaveLength(0);
      expect(mine().getByRole('status')).toHaveTextContent('Updating seats');
      expect(
        within(screen.getByTestId('lobby-game-neighbor')).getByRole('button', { name: 'Join Game' })
      ).toBeEnabled();
      await act(async () => finish());
      expect(screen.queryByTestId('lobby-game-mine')).toBeNull();
      expect(mockNavigate).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: 'Resume game' }));
      expect(mockNavigate).toHaveBeenCalledWith('/game/mine');
      expect(gameApi.getUserGames).toHaveBeenCalledTimes(2);
      expect(gameApi.getGames).toHaveBeenCalledTimes(2);
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(gameApi.leaveGame).not.toHaveBeenCalled();
    }
  );

  describe('distinguish Resume buttons', () => {
    const active = (id: string) =>
      createMockGame({
        id,
        status: 'active',
        playerCount: 2,
        moveCount: 12,
        createdAt: '2026-12-30T14:00:00Z',
      });
    const buttons = () => screen.getAllByRole('button', { name: 'Resume game' });

    async function show(games: ReturnType<typeof active>[]) {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({ games });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
    }

    it('shows distinct IDs when board, seats, actions, rating and start time are identical', async () => {
      const ids = ['practice', 'practice-001', 'practice-002'];
      await show(ids.map(active));
      const resume = buttons();
      expect(resume).toHaveLength(ids.length);
      for (const [index, button] of resume.entries()) {
        const id = ids[index];
        const row = button.closest('li');
        if (!row) throw new Error('Missing game in progress');
        expect(within(row).getByText('Game ID ' + id)).toBeVisible();
        expect(button).toHaveAccessibleDescription(
          new RegExp('8x8.*2 players.*12 actions.*Rated.*Game ID ' + id + '$')
        );
        fireEvent.click(button);
      }
      expect(mockNavigate.mock.calls).toEqual(ids.map((id) => ['/game/' + id]));
      expect(gameApi.getGame).not.toHaveBeenCalled();
    });

    it('keeps the focused description with its game through reordering and a new ID collision', async () => {
      const first = active('abcdefgh-001');
      const other = active('abcdefgh-002');
      const hex = { ...active('hex-game'), boardType: 'hex8', isRated: false };
      await show([first, hex]);
      const target = screen.getByRole('button', {
        name: 'Resume game',
        description: /8x8.*12 actions.*Rated.*Game ID abcdefgh…$/,
      });
      expect(screen.getByText('Game ID abcdefgh…')).toHaveAttribute('title', first.id);
      target.focus();

      (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
        games: [hex, other, { ...first, moveCount: 18 }],
      });
      const changed = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:my_games_changed'
      )?.[1];
      await act(async () => changed());
      const [hexButton, otherButton, moved] = buttons();
      expect(hexButton).toHaveAccessibleDescription(/Hex 8.*Unrated.*Game ID hex-game$/);
      expect(otherButton).toHaveAccessibleDescription(/12 actions.*Game ID abcdefgh-002$/);
      expect(moved).toBe(target);
      expect(target).toHaveFocus();
      expect(target).toHaveAccessibleDescription(/18 actions.*Game ID abcdefgh-001$/);
      expect(screen.queryByText('Game ID abcdefgh…')).toBeNull();
      expect(mockNavigate).not.toHaveBeenCalled();
      fireEvent.click(target);
      expect(mockNavigate.mock.calls).toEqual([['/game/' + first.id]]);
    });
  });

  it('removes a game that ended before subscribe on the first Resume check', async () => {
    const ended = createMockGame({ id: 'ended', status: 'active', playerCount: 2, moveCount: 19 });
    const ongoing = { ...ended, id: 'ongoing', moveCount: 7 };
    (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({ games: [ended, ongoing] });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    expect(screen.getAllByRole('button', { name: 'Resume game' })).toHaveLength(2);
    // The opponent resigns after the list was read, before the lobby could hear it.
    (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
      games: [{ ...ongoing, moveCount: 8 }],
    });
    const connected = mockSocket.on.mock.calls.find(([name]) => name === 'connect')?.[1];
    await act(async () => connected());
    expect(screen.queryByText(/19 actions/)).toBeNull();
    expect(screen.getByText(/8 actions/)).toBeVisible();
    expect(gameApi.getUserGames).toHaveBeenCalledTimes(2);
    expect(gameApi.getGames).toHaveBeenCalledTimes(1);
    expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);
    expect(mockNavigate).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: 'Resume game' }));
    expect(mockNavigate.mock.calls).toEqual([['/game/ongoing']]);
  });

  it('suspends stale public and private seats on reconnect while a missed start becomes Resume', async () => {
    const own = createMockGame({
      allowSpectators: false,
      player1Id: 'test-user',
      player1: { id: 'test-user', username: 'Host' },
      inviteCode: 'room-123',
    });
    const other = createMockGame({ id: 'public' });
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [other] });
    (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [own] });
    await act(async () => {
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
    });
    const connect = mockSocket.on.mock.calls.find(([event]) => event === 'connect')?.[1];
    // The host remains seated through the first subscription.
    (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [own] });
    await act(async () => {
      connect();
    });
    expect(gameApi.getUserGames).toHaveBeenCalledTimes(2);
    const card = (id: string) => within(screen.getByTestId('lobby-game-' + id));
    expect(card(own.id).getByRole('button', { name: /copy (the )?invite link/i })).toBeEnabled();
    expect(card(other.id).getByRole('button', { name: 'Join Game' })).toBeEnabled();
    let finish!: () => void;
    (gameApi.getUserGames as jest.Mock).mockReturnValueOnce(
      new Promise((resolve) => {
        finish = () =>
          resolve({ games: [{ ...own, status: 'active', playerCount: 2, moveCount: 0 }] });
      })
    );
    await act(async () => {
      connect();
    });
    for (const id of [own.id, other.id]) {
      expect(card(id).queryAllByRole('button')).toHaveLength(0);
      expect(card(id).getByRole('status')).toHaveTextContent('Updating seats');
    }
    await act(async () => finish());
    expect(screen.queryByTestId('lobby-game-' + own.id)).toBeNull();
    expect(screen.getByRole('button', { name: 'Resume game' })).toBeEnabled();
    expect(card(other.id).getByRole('button', { name: 'Join Game' })).toBeEnabled();
    expect(gameApi.getUserGames).toHaveBeenCalledTimes(3);
    expect(gameApi.getGame).not.toHaveBeenCalled();
    expect(gameApi.joinGame).not.toHaveBeenCalled();
  });

  it('refreshes a transferred host and does not restore a started game from a late response', async () => {
    const game = createMockGame({ maxPlayers: 3, player2Id: 'other' });
    const updated = createMockGame({
      maxPlayers: 3,
      player1: { id: 'other', username: 'NewHost' },
      player1Id: 'other',
    });
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [game] });
    (gameApi.getGame as jest.Mock).mockResolvedValueOnce(updated);
    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );
    expect(await screen.findByText(/Player1.s Game/)).toBeVisible();
    const emit = (event: string, payload: unknown) =>
      mockSocket.on.mock.calls.find(([name]) => event === name)?.[1](payload);
    await act(async () => emit('lobby:game_joined', { gameId: 'game-1', playerCount: 1 }));
    expect(await screen.findByText(/NewHost.s Game/)).toBeVisible();
    expect(screen.getByText('1/3 players')).toBeVisible();
    let release!: (data: unknown) => void;
    (gameApi.getGame as jest.Mock).mockResolvedValueOnce(
      new Promise((r) => {
        release = r;
      })
    );
    act(() => {
      emit('lobby:game_joined', { gameId: 'game-1', playerCount: 3 });
      emit('lobby:game_started', { gameId: 'game-1' });
    });
    await act(async () => {
      release(game);
    });
    expect(screen.queryByText(/.s Game$/)).toBeNull();
  });

  it('deduplicates a public game seen through HTTP and a live event', async () => {
    const game = createMockGame();
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [game] });
    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );
    expect(await screen.findByText(/Player1.s Game/)).toBeVisible();
    act(() => {
      mockSocket.on.mock.calls.find(([name]) => name === 'lobby:game_created')?.[1](game);
    });
    expect(screen.queryAllByText(/Player1.s Game/)).toHaveLength(1);
  });

  it('drops a late rated match when another tab has already changed accounts', async () => {
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );
    fireEvent.click(await screen.findByRole('button', { name: 'Find Match' }));
    fireEvent.click(screen.getByRole('button', { name: 'Start Searching' }));
    const listener = (event: string) =>
      [...mockSocket.on.mock.calls].reverse().find(([name]) => name === event)?.[1];
    act(() => listener('matchmaking-status')({ inQueue: true, queuePosition: 1 }));
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled();
    localStorage.setItem('token', 'header.' + btoa(JSON.stringify({ userId: 'other' })) + '.sig');
    act(() => listener('match-found')({ gameId: 'cm12345678901234567890123' }));
    expect(mockNavigate).not.toHaveBeenCalled();
    expect(screen.getByText(/your sign-in changed/i)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Find Match' })).toBeEnabled();
    expect(screen.queryByRole('button', { name: 'Cancel' })).toBeNull();
  });

  it('uses the signed-in rating for Find Match and discloses rated play', async () => {
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );
    fireEvent.click(await screen.findByRole('button', { name: 'Find Match' }));
    expect(screen.getByText(/rated game/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Start Searching' }));
    expect(mockSocket.emit).toHaveBeenCalledWith('matchmaking:join', {
      preferences: expect.objectContaining({ ratingRange: { min: 1500, max: 1900 } }),
    });
  });

  it.each([false, true])(
    'cancels an unconfirmed search with transport connected=%s',
    async (connected) => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
      fireEvent.click(await screen.findByRole('button', { name: 'Find Match' }));
      (io as jest.Mock).mockReturnValueOnce({ ...mockSocket, connected });
      fireEvent.click(screen.getByRole('button', { name: 'Start Searching' }));
      const listener = (event: string) =>
        [...mockSocket.on.mock.calls].reverse().find(([name]) => name === event)?.[1];
      const found = listener('match-found');
      const status = listener('matchmaking-status');

      expect(screen.getByTestId('guided-intro-button')).toBeDisabled();
      expect(screen.queryByText(/Queue Position|Est. Wait|Finding Opponent/)).toBeNull();
      const cancel = screen.getByRole('button', { name: 'Cancel search' });
      expect(cancel).toBeVisible();
      expect(screen.getByText(/waiting for matchmaking confirmation/i)).toHaveAttribute(
        'role',
        'status'
      );
      fireEvent.click(cancel);
      expect(
        mockSocket.emit.mock.calls.filter(([event]) => event === 'matchmaking:leave')
      ).toHaveLength(connected ? 1 : 0);
      expect(screen.queryByText(/waiting for matchmaking confirmation/i)).toBeNull();
      expect(mockSocket.disconnect).toHaveBeenCalled();
      expect(screen.getByTestId('guided-intro-button')).toBeEnabled();
      expect(screen.queryByRole('button', { name: 'Cancel search' })).toBeNull();
      act(() => {
        status({ inQueue: true });
        found({ gameId: 'cm12345678901234567890123' });
      });
      expect(screen.queryByText(/Finding Opponent/)).toBeNull();
      expect(mockNavigate).not.toHaveBeenCalled();

      fireEvent.click(screen.getByRole('button', { name: 'Find Match' }));
      fireEvent.click(screen.getByRole('button', { name: 'Start Searching' }));
      act(() => listener('matchmaking-status')({ inQueue: true }));
      expect(screen.queryByRole('button', { name: 'Cancel search' })).toBeNull();
      expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled();
    }
  );

  // The lobby feed has its own socket. Keep callbacks from each rated search separate.
  const startSearch = () => {
    const handlers: Record<string, (payload: unknown) => void> = {};
    const socket = {
      connected: true,
      on: jest.fn((name: string, handler: (payload: unknown) => void) => {
        handlers[name] = handler;
      }),
      emit: jest.fn(),
      disconnect: jest.fn(),
    };
    fireEvent.click(screen.getByRole('button', { name: 'Find Match' }));
    (io as jest.Mock).mockReturnValueOnce(socket);
    fireEvent.click(screen.getByRole('button', { name: 'Start Searching' }));
    expect(socket.emit).toHaveBeenCalledTimes(1);
    expect(socket.emit).toHaveBeenCalledWith('matchmaking:join', expect.anything());
    return { handlers, socket };
  };

  it('recovers Find Match after a malformed status and an unusable error', async () => {
    (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
    render(
      <BrowserRouter>
        <LobbyPage />
      </BrowserRouter>
    );
    await screen.findByRole('button', { name: 'Find Match' });

    const initialSockets = (io as jest.Mock).mock.calls.length;
    const first = startSearch();
    act(() => first.handlers['matchmaking-status']({ inQueue: 'false' }));
    expect(screen.getByText(/waiting for matchmaking confirmation/i)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Cancel search' })).toBeEnabled();
    expect(screen.getByTestId('guided-intro-button')).toBeDisabled();
    expect(screen.queryByText(/Finding Opponent/)).toBeNull();

    act(() =>
      first.handlers.error({ event: 'matchmaking:join', message: { internal: 'details' } })
    );
    expect(screen.getByRole('alert')).toHaveTextContent(
      'Could not confirm matchmaking. Check your games before searching again.'
    );
    expect(screen.queryByText(/details/i)).toBeNull();
    expect(screen.getByRole('button', { name: 'Find Match' })).toBeEnabled();
    expect(screen.getByTestId('guided-intro-button')).toBeEnabled();
    expect(first.socket.disconnect).toHaveBeenCalledTimes(1);
    expect(first.socket.emit).toHaveBeenCalledTimes(1);
    expect(io).toHaveBeenCalledTimes(initialSockets + 1);

    const second = startSearch();
    act(() => {
      first.handlers['matchmaking-status']({ inQueue: true });
      first.handlers['match-found']({ gameId: 'cm12345678901234567890123' });
      first.handlers.error({ event: 'matchmaking:join', message: 'Old search' });
    });
    expect(screen.getByText(/waiting for matchmaking confirmation/i)).toBeVisible();
    expect(screen.queryByRole('alert')).toBeNull();
    expect(mockNavigate).not.toHaveBeenCalled();
    expect(second.socket.disconnect).not.toHaveBeenCalled();

    act(() => second.handlers['matchmaking-status']({ inQueue: true }));
    expect(screen.getByText(/Finding Opponent/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeEnabled();
    act(() => second.handlers.error({ event: 'matchmaking:leave', message: 'Please wait.' }));
    expect(screen.getByRole('alert')).toHaveTextContent(/^Please wait\.$/);
    expect(screen.getByRole('button', { name: 'Find Match' })).toBeEnabled();
    expect(second.socket.disconnect).toHaveBeenCalledTimes(1);
    expect(io).toHaveBeenCalledTimes(initialSockets + 2);
  });

  describe('rated search recovery', () => {
    beforeEach(async () => {
      jest.useFakeTimers();
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
    });
    afterEach(() => {
      jest.useRealTimers();
    });

    const committed = () =>
      createMockGame({
        id: 'recovered',
        status: 'active',
        playerCount: 2,
        player2Id: 'test-user',
        moveCount: 0,
      });

    it('keeps the recovered game when an older lobby read finishes last', async () => {
      const { handlers } = startSearch();
      let finish!: () => void;
      (gameApi.getUserGames as jest.Mock)
        .mockReturnValueOnce(
          new Promise((resolve) => {
            finish = () => resolve({ games: [] });
          })
        )
        .mockResolvedValueOnce({ games: [committed()] });
      const reload = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:my_games_changed'
      )?.[1];
      await act(async () => {
        reload();
      });
      expect(gameApi.getUserGames).toHaveBeenCalledTimes(2);
      await act(async () => {
        handlers['match-found']({});
      });
      expect(screen.getByRole('button', { name: 'Resume game' })).toBeEnabled();
      await act(async () => finish());
      fireEvent.click(screen.getByRole('button', { name: 'Resume game' }));
      expect(mockNavigate).toHaveBeenCalledWith('/game/recovered');
      expect(gameApi.getUserGames).toHaveBeenCalledTimes(3);
    });

    it.each(['missing ID', 'disconnect', 'timeout', 'unconfirmed error'])(
      'finds an already committed match after %s without joining again',
      async (reason) => {
        const { handlers, socket } = startSearch();
        (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({ games: [committed()] });
        await act(async () => {
          if (reason === 'missing ID') handlers['match-found']({});
          if (reason === 'unconfirmed error') handlers.error({ event: 'matchmaking:join' });
          if (reason === 'disconnect') {
            handlers['matchmaking-status']({ inQueue: true });
            handlers.disconnect('transport close');
          }
          if (reason === 'timeout') jest.advanceTimersByTime(30000);
          // Late events for the retired search cannot redirect or start a second read.
          handlers.disconnect('transport close');
          handlers['match-found']({ gameId: 'cm12345678901234567890123' });
        });
        expect(mockNavigate).not.toHaveBeenCalled();
        expect(screen.getByText(/check your games/i)).toBeVisible();
        expect(screen.getByRole('button', { name: 'Find Match' })).toBeEnabled();
        expect(screen.getByTestId('guided-intro-button')).toBeEnabled();
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(2);
        expect(gameApi.getUserGames).toHaveBeenLastCalledWith(
          'test-user',
          expect.objectContaining({ status: 'active' }),
          'test-user'
        );
        expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);
        expect(gameApi.getGames).toHaveBeenCalledTimes(1);
        fireEvent.click(screen.getByRole('button', { name: 'Resume game' }));
        expect(mockNavigate).toHaveBeenCalledWith('/game/recovered');
        expect(socket.emit.mock.calls.filter(([name]) => name === 'matchmaking:join')).toHaveLength(
          1
        );
        expect(gameApi.joinGame).not.toHaveBeenCalled();
      }
    );

    it.each(['missing result', 'cancel pending', 'cancel confirmed'])(
      'lets the player find a late rated game after %s without retrying the search',
      async (reason) => {
        const button = (name: string) => screen.getByRole('button', { name });
        const { handlers, socket } = startSearch();
        expect(screen.queryByRole('button', { name: 'Check my games' })).toBeNull();
        await act(async () => {
          if (reason === 'missing result') handlers['match-found']({});
          if (reason === 'cancel confirmed') handlers['matchmaking-status']({ inQueue: true });
        });
        if (reason !== 'missing result') {
          fireEvent.click(button(reason === 'cancel pending' ? 'Cancel search' : 'Cancel'));
        }
        expect(screen.queryByRole('button', { name: 'Resume game' })).toBeNull();
        const before = reason === 'missing result' ? 2 : 1;
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(before);

        // The match committed after the last read and its socket is already gone.
        let finish!: () => void;
        (gameApi.getUserGames as jest.Mock).mockReturnValueOnce(
          new Promise((resolve) => {
            finish = () => resolve({ games: [committed()] });
          })
        );
        const check = button('Check my games');
        fireEvent.click(check);
        expect(check).toBeDisabled();
        fireEvent.click(check);
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(before + 1);
        await act(async () => finish());
        expect(check).toBeEnabled();
        expect(mockNavigate).not.toHaveBeenCalled();
        fireEvent.click(button('Resume game'));
        expect(mockNavigate).toHaveBeenCalledWith('/game/recovered');
        expect(gameApi.joinGame).not.toHaveBeenCalled();
        expect(gameApi.getGames).toHaveBeenCalledTimes(1);
        expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);
        expect(socket.emit.mock.calls.filter(([name]) => name === 'matchmaking:join')).toHaveLength(
          1
        );
      }
    );

    it('distinguishes an empty check from an incomplete result and keeps the action available', async () => {
      startSearch();
      fireEvent.click(screen.getByRole('button', { name: 'Cancel search' }));
      const check = screen.getByRole('button', { name: 'Check my games' });
      expect(screen.queryByText('No active games found.')).toBeNull();
      await act(async () => {
        fireEvent.click(check);
      });
      expect(screen.getByText('No active games found.')).toBeVisible();
      (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({ games: [null] });
      await act(async () => {
        fireEvent.click(check);
      });
      expect(screen.queryByText('No active games found.')).toBeNull();
      expect(screen.getByText(/games in progress may be out of date/i)).toBeVisible();
      expect(check).toBeEnabled();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it('does not check someone else’s games before a sign-out event reaches the lobby', async () => {
      startSearch();
      fireEvent.click(screen.getByRole('button', { name: 'Cancel search' }));
      localStorage.removeItem('token');
      jest.mocked(gameViewerSession).mockReturnValueOnce(null);
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Check my games' }));
      });
      expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
      expect(screen.getByText(/sign in again to check/i)).toBeVisible();
      expect(screen.queryByText('No active games found.')).toBeNull();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it('brings back the lobby list when checking from an open Create form', async () => {
      startSearch();
      fireEvent.click(screen.getByRole('button', { name: 'Cancel search' }));
      fireEvent.click(
        within(screen.getByRole('banner')).getByRole('button', { name: /Create Game/ })
      );
      expect(screen.getByRole('heading', { name: 'Create Backend Game' })).toBeVisible();
      (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({ games: [committed()] });
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Check my games' }));
      });
      expect(screen.getByRole('button', { name: 'Resume game' })).toBeEnabled();
      expect(gameApi.createGame).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
    });

    it.each(['cancel', 'sign out', 'match', 'queue ended'])(
      'skips an extra personal read after %s',
      async (reason) => {
        const { handlers } = startSearch();
        await act(async () => {
          if (reason === 'cancel')
            fireEvent.click(screen.getByRole('button', { name: 'Cancel search' }));
          if (reason === 'sign out') localStorage.removeItem('token');
          if (reason === 'match') handlers['match-found']({ gameId: 'cm12345678901234567890123' });
          if (reason === 'queue ended') handlers['matchmaking-status']({ inQueue: false });
          handlers.disconnect('transport close');
        });
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
        expect(mockNavigate).toHaveBeenCalledTimes(reason === 'match' ? 1 : 0);
      }
    );
  });

  describe('Game Display', () => {
    it('should display available games', async () => {
      const games = [
        createMockGame({
          id: 'game-1',
          player1: { id: 'user-1', username: 'Alice', rating: 1500 },
        }),
        createMockGame({ id: 'game-2', player1: { id: 'user-2', username: 'Bob', rating: 1600 } }),
      ];

      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Alice's Game/i)).toBeInTheDocument();
        expect(screen.getByText(/Bob's Game/i)).toBeInTheDocument();
      });
    });

    it('should show loading spinner while fetching games', () => {
      (gameApi.getAvailableGames as jest.Mock).mockImplementation(
        () => new Promise(() => {}) // Never resolves
      );

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      expect(screen.getByRole('status')).toBeInTheDocument();
    });

    it('should show empty state when no games available', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/No games available/i)).toBeInTheDocument();
        expect(screen.getByText(/Be the first to create a game/i)).toBeInTheDocument();
      });
    });
  });

  describe('Filtering', () => {
    it('should filter games by board type', async () => {
      const games = [
        createMockGame({
          id: 'game-1',
          boardType: 'square8',
          player1: { id: 'u1', username: 'Alice' },
        }),
        createMockGame({
          id: 'game-2',
          boardType: 'hexagonal',
          player1: { id: 'u2', username: 'Bob' },
        }),
      ];

      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Alice's Game/i)).toBeInTheDocument();
        expect(screen.getByText(/Bob's Game/i)).toBeInTheDocument();
      });

      // Filter by hexagonal
      const boardTypeSelect = screen.getByLabelText(/Board Type/i);
      fireEvent.change(boardTypeSelect, { target: { value: 'hexagonal' } });

      await waitFor(() => {
        expect(screen.queryByText(/Alice's Game/i)).not.toBeInTheDocument();
        expect(screen.getByText(/Bob's Game/i)).toBeInTheDocument();
      });
    });

    it('should filter games by rated status', async () => {
      const games = [
        createMockGame({ id: 'game-1', isRated: true, player1: { id: 'u1', username: 'Alice' } }),
        createMockGame({ id: 'game-2', isRated: false, player1: { id: 'u2', username: 'Bob' } }),
      ];

      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Alice's Game/i)).toBeInTheDocument();
      });

      // Filter by unrated
      const gameTypeSelect = screen.getByLabelText(/Game Type/i);
      fireEvent.change(gameTypeSelect, { target: { value: 'false' } });

      await waitFor(() => {
        expect(screen.queryByText(/Alice's Game/i)).not.toBeInTheDocument();
        expect(screen.getByText(/Bob's Game/i)).toBeInTheDocument();
      });
    });

    it('should filter games by search term', async () => {
      const games = [
        createMockGame({ id: 'game-alice', player1: { id: 'u1', username: 'Alice' } }),
        createMockGame({ id: 'game-bob', player1: { id: 'u2', username: 'Bob' } }),
      ];

      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Alice's Game/i)).toBeInTheDocument();
      });

      // Search for "bob"
      const searchInput = screen.getByPlaceholderText(/Creator name or game ID/i);
      fireEvent.change(searchInput, { target: { value: 'bob' } });

      await waitFor(() => {
        expect(screen.queryByText(/Alice's Game/i)).not.toBeInTheDocument();
        expect(screen.getByText(/Bob's Game/i)).toBeInTheDocument();
      });
    });

    it('should clear all filters', async () => {
      const games = [
        createMockGame({
          id: 'game-1',
          boardType: 'square8',
          player1: { id: 'u1', username: 'Alice' },
        }),
        createMockGame({
          id: 'game-2',
          boardType: 'hexagonal',
          player1: { id: 'u2', username: 'Bob' },
        }),
      ];

      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Alice's Game/i)).toBeInTheDocument();
      });

      // Apply filter
      const boardTypeSelect = screen.getByLabelText(/Board Type/i);
      fireEvent.change(boardTypeSelect, { target: { value: 'hexagonal' } });

      await waitFor(() => {
        expect(screen.queryByText(/Alice's Game/i)).not.toBeInTheDocument();
      });

      // Clear all filters
      const clearButton = screen.getByText(/Clear All Filters/i);
      fireEvent.click(clearButton);

      await waitFor(() => {
        expect(screen.getByText(/Alice's Game/i)).toBeInTheDocument();
        expect(screen.getByText(/Bob's Game/i)).toBeInTheDocument();
      });
    });
  });

  describe('Sorting', () => {
    it('counts reserved seats consistently for sorting and joining', async () => {
      const open = createMockGame({ id: 'open' });
      const full = createMockGame({
        id: 'reserved',
        gameState: JSON.stringify({ aiOpponents: { count: 3 } }),
      });
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValueOnce({ games: [open, full] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      fireEvent.change(screen.getByDisplayValue(/Newest First/i), { target: { value: 'players' } });
      const [first, second] = screen.getAllByTestId(/^lobby-game-/);
      expect(first).toHaveAttribute('data-testid', 'lobby-game-reserved');
      expect(within(first).getByText('2/2 players')).toBeVisible();
      expect(within(first).getByRole('button', { name: 'Game Full' })).toBeDisabled();
      expect(within(first).queryByRole('button', { name: 'Join Game' })).toBeNull();
      expect(within(second).getByRole('button', { name: 'Join Game' })).toBeEnabled();
    });

    it('should sort games by creation date (newest first)', async () => {
      const games = [
        createMockGame({
          id: 'game-1',
          player1: { id: 'u1', username: 'Alice' },
          createdAt: new Date('2024-01-01'),
        }),
        createMockGame({
          id: 'game-2',
          player1: { id: 'u2', username: 'Bob' },
          createdAt: new Date('2024-01-02'),
        }),
      ];

      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        const gameHeadings = screen.getAllByRole('heading', { name: /'s Game/i });
        expect(gameHeadings[0]).toHaveTextContent("Bob's Game");
      });
    });

    it('should sort games by board type', async () => {
      const games = [
        createMockGame({
          id: 'game-1',
          boardType: 'square8',
          player1: { id: 'u1', username: 'Alice' },
        }),
        createMockGame({
          id: 'game-2',
          boardType: 'hexagonal',
          player1: { id: 'u2', username: 'Bob' },
        }),
      ];

      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Alice's Game/i)).toBeInTheDocument();
      });

      // Change sort to board type
      const sortSelect = screen.getByDisplayValue(/Newest First/i);
      fireEvent.change(sortSelect, { target: { value: 'board_type' } });

      await waitFor(() => {
        const gameHeadings = screen.getAllByRole('heading', { name: /'s Game/i });
        // hexagonal (Bob's game) should come before square8 (Alice's game)
        expect(gameHeadings[0]).toHaveTextContent("Bob's Game");
      });
    });
  });

  describe('WebSocket Real-time Updates', () => {
    const emitSocketEvent = (event: string) => {
      for (const [name, callback] of mockSocket.on.mock.calls) {
        if (name === event) callback();
      }
    };

    afterEach(() => {
      mockSocket.auth = {};
    });

    it.each(['token renewal', 'transport retry'])(
      'recovers a missed private start on the first subscription after %s',
      async (cause) => {
        const room = createMockGame({
          id: 'private',
          allowSpectators: false,
          player2Id: 'test-user',
        });
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
        (gameApi.getGames as jest.Mock).mockResolvedValueOnce({ games: [room] });
        await act(async () => {
          render(
            <BrowserRouter>
              <LobbyPage />
            </BrowserRouter>
          );
        });
        expect(screen.getByRole('button', { name: 'Leave game' })).toBeEnabled();
        // The initial lists succeeded before the socket authenticated.
        // Another tab renewed the token while the room started.
        const token = localStorage.getItem('token');
        if (!token) throw new Error('Expected a signed-in lobby viewer');
        mockSocket.auth = { token };
        const renewed =
          'test.' + btoa(JSON.stringify({ userId: 'test-user', rotation: 2 })) + '.signature';
        localStorage.setItem('token', renewed);
        if (cause === 'token renewal') {
          const rejected = mockSocket.on.mock.calls.find(([name]) => name === 'connect_error')?.[1];
          await act(async () => rejected(new Error('authentication required')));
          expect(mockSocket.connect).toHaveBeenCalledTimes(1);
        } else {
          const attempt = mockSocket.io.on.mock.calls.find(
            ([name]) => name === 'reconnect_attempt'
          )?.[1];
          act(() => attempt());
        }
        expect(mockSocket.auth.token).toBe(renewed);
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(1);
        (gameApi.getUserGames as jest.Mock).mockResolvedValueOnce({
          games: [{ ...room, status: 'active', moveCount: 2, playerCount: 2 }],
        });
        await act(async () => emitSocketEvent('connect'));
        expect(mockSocket.emit).toHaveBeenCalledWith('lobby:subscribe');
        expect(screen.queryByRole('button', { name: 'Leave game' })).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: 'Resume game' }));
        expect(mockNavigate).toHaveBeenCalledWith('/game/private');
        expect(gameApi.getUserGames).toHaveBeenCalledTimes(2);
        expect(gameApi.leaveGame).not.toHaveBeenCalled();
      }
    );

    it.each(['retry', 'another control'])(
      'preserves keyboard focus on %s after a paused lobby refresh',
      async (target) => {
        const rooms = { games: [createMockGame()] };
        (gameApi.getAvailableGames as jest.Mock).mockResolvedValue(rooms);
        await act(async () => {
          render(
            <BrowserRouter>
              <LobbyPage />
            </BrowserRouter>
          );
        });
        act(() => emitSocketEvent('disconnect'));
        const retry = screen.getByRole('button', { name: 'Refresh games' });
        const join = screen.getByRole('button', { name: 'Join Game' });
        let finish!: () => void;
        (gameApi.getAvailableGames as jest.Mock).mockReturnValueOnce(
          new Promise((resolve) => {
            finish = () => resolve(rooms);
          })
        );
        retry.focus();
        fireEvent.click(retry);
        expect(retry).toBeDisabled();
        // Chrome blurs disabled buttons automatically. JSDOM retains focus.
        join.focus();
        if (target === 'retry') join.blur();
        await act(async () => finish());
        expect(retry).toBeEnabled();
        expect(target === 'retry' ? retry : join).toHaveFocus();
        expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(2);
        expect(gameApi.joinGame).not.toHaveBeenCalled();
      }
    );

    it('lets a player refresh during a lost connection without claiming live updates resumed', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      act(() => emitSocketEvent('connect'));
      act(() => emitSocketEvent('disconnect'));
      expect(screen.getByText(/live updates are paused/i)).toBeVisible();
      expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [createMockGame()] });
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Refresh games' }));
      });
      expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();
      expect(screen.getByText(/live updates are paused/i)).toBeVisible();
      expect(mockSocket.connect).not.toHaveBeenCalled();
      await act(async () => emitSocketEvent('connect'));
      expect(screen.queryByText(/live updates are paused/i)).toBeNull();
      expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(3);
      expect(gameApi.joinGame).not.toHaveBeenCalled();
    });

    it('updates the manager credentials and detaches its listener on unmount', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      const view = render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );
      const handler = mockSocket.io.on.mock.calls.find(
        ([event]) => event === 'reconnect_attempt'
      )?.[1];
      expect(handler).toBeDefined();
      const renewed =
        'test.' + btoa(JSON.stringify({ userId: 'test-user', rotation: 3 })) + '.signature';
      localStorage.setItem('token', renewed);
      await act(async () => handler());
      expect(mockSocket.auth.token).toBe(renewed);
      view.unmount();
      expect(mockSocket.io.off).toHaveBeenCalledWith('reconnect_attempt', handler);
    });

    it('should subscribe to lobby updates on mount', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      // Simulate a successful WebSocket connection so the component's
      // `connect` handler can emit the subscribe event.
      const connectHandler = (mockSocket.on as jest.Mock).mock.calls.find(
        ([event]) => event === 'connect'
      )?.[1];

      if (connectHandler) {
        connectHandler();
      }

      await waitFor(() => {
        expect(mockSocket.emit).toHaveBeenCalledWith('lobby:subscribe');
      });
    });

    it('should add new games when lobby:game_created event is received', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/No games available/i)).toBeInTheDocument();
      });

      // Simulate WebSocket event
      const onHandler = mockSocket.on.mock.calls.find(
        (call) => call[0] === 'lobby:game_created'
      )?.[1];
      if (onHandler) {
        const newGame = createMockGame({
          id: 'new-game',
          player1: { id: 'u1', username: 'NewPlayer' },
        });
        onHandler(newGame);
      }

      await waitFor(() => {
        expect(screen.getByText(/NewPlayer's Game/i)).toBeInTheDocument();
      });
    });

    it('should remove games when lobby:game_started event is received', async () => {
      const games = [createMockGame({ id: 'game-1', player1: { id: 'u1', username: 'Alice' } })];
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Alice's Game/i)).toBeInTheDocument();
      });

      // Simulate game started event
      const onHandler = mockSocket.on.mock.calls.find(
        (call) => call[0] === 'lobby:game_started'
      )?.[1];
      if (onHandler) {
        onHandler({ gameId: 'game-1' });
      }

      await waitFor(() => {
        expect(screen.queryByText(/Alice's Game/i)).not.toBeInTheDocument();
      });
    });

    it('should unsubscribe from lobby on unmount', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });

      const { unmount } = render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      unmount();

      await waitFor(() => {
        expect(mockSocket.emit).toHaveBeenCalledWith('lobby:unsubscribe');
        expect(mockSocket.disconnect).toHaveBeenCalled();
      });
    });
  });

  describe('Game Actions', () => {
    it('should join game when join button is clicked', async () => {
      const games = [
        createMockGame({ id: 'game-1', player1: { id: 'other-user', username: 'Alice' } }),
      ];
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });
      (gameApi.joinGame as jest.Mock).mockResolvedValue({ id: 'game-1' });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByRole('button', { name: /Join Game/i })).toBeInTheDocument();
      });

      const joinButton = screen.getByRole('button', { name: /Join Game/i });
      fireEvent.click(joinButton);

      await waitFor(() => {
        expect(gameApi.joinGame).toHaveBeenCalledWith('game-1', 'test-user');
        expect(mockNavigate).toHaveBeenCalledWith('/game/game-1');
      });
    });

    it('does not offer a live filter for waiting discovery or count personal games as public', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });
      (gameApi.getUserGames as jest.Mock).mockResolvedValue({
        games: [createMockGame({ id: 'mine', status: 'active', moveCount: 5, playerCount: 2 })],
      });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      expect(screen.getByRole('button', { name: 'Resume game' })).toBeEnabled();
      expect(screen.queryByLabelText('Show games in progress')).toBeNull();
      expect(screen.getByText('No games available')).toBeVisible();
      expect(screen.getByText(/spectator link/i)).toBeVisible();
      expect(gameApi.getGame).not.toHaveBeenCalled();
    });

    it('requires explicit spectator permissions without hiding an open seat', async () => {
      const games = [createMockGame({ allowSpectators: 'false' })];
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      expect(screen.getByRole('button', { name: 'Join Game' })).toBeEnabled();
      expect(screen.queryByRole('button', { name: /Watch/i })).toBeNull();
    });

    it('shows only eligible live games alongside waiting rooms and only offers Watch', async () => {
      const live = createMockGame({ id: 'live', status: 'active', player2Id: 'other' });
      const games = [
        createMockGame(),
        live,
        { ...live, id: 'private', allowSpectators: false },
        { ...live, id: 'ambiguous', allowSpectators: 'true' },
        { ...live, id: 'ended', status: 'completed' },
        { ...live, id: 'mine', player2Id: 'test-user' },
        { ...live, id: 'unknown', player2Id: undefined },
        { ...live, id: 'conflict', player2: { id: 'test-user' } },
      ];
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      expect(screen.queryByTestId('lobby-game-live')).toBeNull();
      fireEvent.click(screen.getByLabelText('Show games in progress'));
      expect(screen.getAllByTestId(/^lobby-game-/)).toHaveLength(2);
      expect(screen.getByTestId('lobby-game-game-1')).toBeVisible();
      const card = within(screen.getByTestId('lobby-game-live'));
      expect(card.getAllByRole('button')).toHaveLength(1);
      fireEvent.click(card.getByRole('button', { name: /Watch/i }));
      expect(mockNavigate).toHaveBeenCalledWith('/spectate/live');
      expect(gameApi.joinGame).not.toHaveBeenCalled();
      expect(gameApi.getAvailableGames).toHaveBeenCalledTimes(1);
      fireEvent.click(screen.getByText('Clear All Filters'));
      expect(screen.queryByTestId('lobby-game-live')).toBeNull();
    });

    it('restores the true empty state when the last live room goes away', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({
        games: [createMockGame({ status: 'active', player2Id: 'other' })],
      });
      await act(async () => {
        render(
          <BrowserRouter>
            <LobbyPage />
          </BrowserRouter>
        );
      });
      fireEvent.click(screen.getByLabelText('Show games in progress'));
      expect(screen.getByTestId('lobby-game-game-1')).toBeVisible();
      const cancelled = mockSocket.on.mock.calls.find(
        ([name]) => name === 'lobby:game_cancelled'
      )?.[1];
      act(() => cancelled({ gameId: 'game-1' }));
      expect(screen.queryByLabelText('Show games in progress')).toBeNull();
      expect(screen.getByText('No games available')).toBeVisible();
      expect(screen.queryByText('No games match your filters')).toBeNull();
    });

    it('should navigate to game when spectate button is clicked', async () => {
      const games = [createMockGame({ id: 'game-1', player1: { id: 'u1', username: 'Alice' } })];
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByRole('button', { name: /Watch/i })).toBeEnabled();
      });

      const spectateButton = screen.getByRole('button', { name: /Watch/i });
      fireEvent.click(spectateButton);

      await waitFor(() => {
        expect(mockNavigate).toHaveBeenCalledWith('/spectate/game-1');
      });
    });

    it('should show error when join fails', async () => {
      const games = [createMockGame({ id: 'game-1', player1: { id: 'u1', username: 'Alice' } })];
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });
      (gameApi.joinGame as jest.Mock).mockRejectedValue(new Error('Game is full'));

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByRole('button', { name: /Join Game/i })).toBeInTheDocument();
      });

      const joinButton = screen.getByRole('button', { name: /Join Game/i });
      fireEvent.click(joinButton);

      await waitFor(() => {
        expect(screen.getByText(/Game is full/i)).toBeInTheDocument();
      });
    });
  });

  describe('Empty States', () => {
    it('should show filtered empty state with clear filters button', async () => {
      const games = [
        createMockGame({ boardType: 'square8', player1: { id: 'u1', username: 'Alice' } }),
      ];
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/Alice's Game/i)).toBeInTheDocument();
      });

      // Apply filter that matches nothing
      const boardTypeSelect = screen.getByLabelText(/Board Type/i);
      fireEvent.change(boardTypeSelect, { target: { value: 'hexagonal' } });

      await waitFor(() => {
        expect(screen.getByText(/No games match your filters/i)).toBeInTheDocument();
        expect(screen.getByText(/Clear Filters/i)).toBeInTheDocument();
      });
    });

    it('should show create game prompt in empty lobby', async () => {
      (gameApi.getAvailableGames as jest.Mock).mockResolvedValue({ games: [] });

      render(
        <BrowserRouter>
          <LobbyPage />
        </BrowserRouter>
      );

      await waitFor(() => {
        expect(screen.getByText(/No games available/i)).toBeInTheDocument();

        // Scope the query to the empty-lobby prompt so we don't fail when
        // multiple "Create Game" buttons exist (e.g. header + empty state).
        const emptyPrompt = screen.getByText(/Be the first to create a game!/i).closest('div');

        expect(emptyPrompt).not.toBeNull();
        expect(within(emptyPrompt as HTMLElement).getByText(/Create Game/i)).toBeInTheDocument();
      });
    });
  });
});
