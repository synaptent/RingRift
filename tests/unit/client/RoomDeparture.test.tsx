import { act, fireEvent, render, renderHook, screen } from '@testing-library/react';
import { MemoryRouter, useLocation } from 'react-router-dom';
import { toast } from 'react-hot-toast';
import { WaitingRoom } from '../../../src/client/components/backend/WaitingRoom';
import {
  useBackendGameStatus,
  type UseBackendGameStatusDeps,
} from '../../../src/client/hooks/useBackendGameStatus';
import api from '../../../src/client/services/api';
import { createTestGameState } from '../../utils/fixtures';

jest.mock('react-hot-toast', () => ({ toast: { success: jest.fn(), error: jest.fn() } }));

const original = api.defaults.adapter;
const board = createTestGameState({ id: 'room', numPlayers: 2 });
const viewer = board.players[0].id;
const other = board.players[1].id;
const writes: unknown[] = [];

function signIn(userId: string, suffix = 'initial') {
  const token = 'header.' + btoa(JSON.stringify({ userId })) + '.' + suffix;
  localStorage.setItem('token', token);
  return token;
}

function respond(afterWrite?: () => void) {
  api.defaults.adapter = async (config) => {
    if (config.method === 'post') {
      writes.push([config.url, config.headers.Authorization, JSON.parse(config.data)]);
      afterWrite?.();
    }
    const game = {
      id: board.id,
      player1Id: viewer,
      status: 'waiting',
      maxPlayers: 3,
      allowSpectators: false,
    };
    return {
      config,
      status: 200,
      statusText: 'OK',
      headers: {},
      data: { success: true, data: { game } },
    };
  };
}

beforeEach(() => {
  jest.clearAllMocks();
  writes.length = 0;
  signIn(viewer);
  respond();
});

afterEach(() => {
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  localStorage.removeItem('token');
});

function resignAs(
  viewerId: string | undefined,
  gameState = board,
  weirdStateType: UseBackendGameStatusDeps['weirdStateType'] = 'none'
) {
  const deps: UseBackendGameStatusDeps = {
    boardSession: new AbortController().signal,
    gameId: board.id,
    routeGameId: board.id,
    gameState,
    victoryState: null,
    viewerId,
    weirdStateType,
    weirdStateFirstSeenAt: null,
    weirdStateResignReported: new Set(),
    markWeirdStateResignReported: jest.fn(),
  };
  return renderHook(() => useBackendGameStatus(deps)).result;
}

function Location() {
  return <span data-testid="page">{useLocation().pathname}</span>;
}

async function open(status: 'waiting' | 'active') {
  if (status === 'active') {
    const result = resignAs(viewer);
    expect(result.current.canResign).toBe(true);
    return {
      submit: () => result.current.handleResign(),
      success: () => jest.mocked(toast.success).mock.calls.length > 0,
    };
  }
  render(
    <MemoryRouter initialEntries={['/room']}>
      <WaitingRoom gameId={board.id} boardLabel="Square" players={board.players} userId={viewer} />
      <Location />
    </MemoryRouter>
  );
  await screen.findByText(/2 of 3 seats filled/);
  const button = screen.getByRole('button', { name: 'Leave game' });
  return {
    submit: () => {
      fireEvent.click(button);
    },
    success: () => screen.getByTestId('page').textContent === '/lobby',
  };
}

// A second tab can replace storage before this tab receives the storage event.
// Exercise the real Axios interceptors, replacing only the network adapter.
describe.each(['waiting', 'active'] as const)('%s departure', (status) => {
  it.each(['before', 'queued', 'logout'] as const)(
    'blocks a changed sign-in (%s)',
    async (timing) => {
      const room = await open(status);
      await act(async () => {
        if (timing === 'before') signIn(other);
        if (timing === 'logout') localStorage.removeItem('token');
        const pending = room.submit();
        if (timing === 'queued') signIn(other);
        await pending;
      });
      expect(writes).toEqual([]);
      expect(room.success()).toBe(false);
    }
  );

  it('does not confirm a sent departure under a different account', async () => {
    const room = await open(status);
    respond(() => signIn(other));
    await act(async () => {
      await room.submit();
    });
    expect(writes).toHaveLength(1);
    expect(room.success()).toBe(false);
  });

  it('allows a renewed token for the same player with the expected status', async () => {
    const room = await open(status);
    const token = signIn(viewer, 'renewed');
    await act(async () => {
      await room.submit();
    });
    expect(writes).toEqual([['/games/room/leave', 'Bearer ' + token, { expectedStatus: status }]]);
    expect(room.success()).toBe(true);
  });
});

it.each([undefined, 'spectator'])('does not offer a two-player resignation to %s', async (id) => {
  const result = resignAs(id);
  expect(result.current.canResign).toBe(false);
  await act(async () => {
    await result.current.handleResign();
  });
  expect(writes).toEqual([]);
});

it.each(['resign', 'timeout'] as const)('ignores a seat with a recorded %s', async (type) => {
  const state = createTestGameState({ id: board.id, numPlayers: 3 });
  state.rulesOptions = { departureProtocol: 'play-on-v1' };
  state.moveHistory = [
    {
      id: 'left',
      type,
      player: 1,
      to: { x: 0, y: 0 },
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    },
  ];
  const result = resignAs(viewer, state);
  expect(result.current.canResign).toBe(false);
  await act(async () => result.current.handleResign());
  expect(writes).toEqual([]);
});

it('does not let an AI seat resign', async () => {
  const state = createTestGameState({ id: board.id, numPlayers: 2 });
  state.players[0].type = 'ai';
  const result = resignAs(viewer, state);
  expect(result.current.canResign).toBe(false);
  await act(async () => result.current.handleResign());
  expect(writes).toEqual([]);
});

it.each([false, true])(
  'keeps the resignation report with its sender (switch before report = %s)',
  async (changed) => {
    const result = resignAs(viewer, board, 'active-no-moves-movement');
    const owner = signIn(viewer, 'renewed');
    const interceptor = api.interceptors.request.use((config) => {
      if (changed && config.url === '/telemetry/rules-ux') signIn(other);
      return config;
    });
    try {
      await act(async () => result.current.handleResign());
      expect(toast.success).toHaveBeenCalledTimes(1);
      expect(writes[0]).toEqual([
        '/games/room/leave',
        'Bearer ' + owner,
        { expectedStatus: 'active' },
      ]);
      expect(writes).toHaveLength(changed ? 1 : 2);
      if (!changed) {
        expect(writes[1]).toEqual([
          '/telemetry/rules-ux',
          'Bearer ' + owner,
          expect.objectContaining({ type: 'rules_weird_state_resign' }),
        ]);
        expect(writes[1]).not.toHaveProperty('2.viewerId');
        expect(writes[1]).not.toHaveProperty('2.userId');
      }
    } finally {
      api.interceptors.request.eject(interceptor);
    }
  }
);

it.each(['before', 'queued'] as const)(
  'does not report a resignation for a blocked action (%s)',
  async (when) => {
    const result = resignAs(viewer, board, 'active-no-moves-movement');
    await act(async () => {
      if (when === 'before') signIn(other);
      const pending = result.current.handleResign();
      if (when === 'queued') signIn(other);
      await pending;
    });
    expect(writes).toEqual([]);
    expect(toast.success).not.toHaveBeenCalled();
  }
);
