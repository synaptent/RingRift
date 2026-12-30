import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import LobbyPage from '../../../src/client/pages/LobbyPage';
import api from '../../../src/client/services/api';
import { prepareAIRequest } from '../../../src/client/utils/aiOpponent';
import { storeDifficultyCalibrationSession } from '../../../src/client/utils/difficultyCalibrationTelemetry';

// Hold React on the viewer shown when they clicked. A different tab can
// replace the token before the browser delivers its storage event here.
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'first', rating: 1400 } }),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({ prepareAIRequest: jest.fn() }));
jest.mock('../../../src/client/utils/difficultyCalibrationTelemetry', () => ({
  storeDifficultyCalibrationSession: jest.fn(),
  sendDifficultyCalibrationEvent: jest.fn(),
}));
jest.mock('../../../src/client/hooks/useMatchmaking', () => ({ useMatchmaking: () => ({}) }));
jest.mock('../../../src/client/components/AILevelAvailability', () => ({
  AILevelAvailability: () => null,
}));
const mockRemove = jest.fn();
const mockRefresh = jest.fn();
jest.mock('../../../src/client/hooks/useLobbyGames', () => ({
  useLobbyGames: () => ({
    activeGames: [],
    checkingSeatIds: new Set<string>(),
    availableGames: ['open', 'mine'].map((id) => ({
      id,
      status: 'waiting',
      boardType: 'square8',
      maxPlayers: 2,
      isRated: false,
      timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
      player1: { id: id === 'mine' ? 'first' : 'host', username: 'Host' },
      createdAt: '2026-12-01T00:00:00Z',
    })),
    isLoadingGames: false,
    fetchAvailableGames: mockRefresh,
    removeGame: mockRemove,
  }),
}));

const first = 'header.' + btoa(JSON.stringify({ userId: 'first' })) + '.initial';
const second = 'header.' + btoa(JSON.stringify({ userId: 'second' })) + '.other';
const original = api.defaults.adapter;
const requests: unknown[] = [];
const switchAccount = () => localStorage.setItem('token', second);

function respond(afterSend?: () => void) {
  api.defaults.adapter = async (config) => {
    requests.push([config.url, config.headers.Authorization]);
    afterSend?.();
    return {
      config,
      status: 200,
      statusText: 'OK',
      headers: {},
      data: { success: true, data: { game: { id: 'open' } } },
    };
  };
}
beforeEach(() => {
  jest.clearAllMocks();
  requests.length = 0;
  localStorage.setItem('token', first);
  respond();
  render(
    <MemoryRouter initialEntries={['/lobby']}>
      <Routes>
        <Route path="/lobby" element={<LobbyPage />} />
        <Route path="/game/:id" element={<div>Game screen</div>} />
      </Routes>
    </MemoryRouter>
  );
});
afterEach(() => {
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  localStorage.removeItem('token');
});

it('rechecks a custom game when the viewer changes between opening and submitting the form', async () => {
  fireEvent.click(screen.getByRole('button', { name: '+ Create Game' }));
  fireEvent.click(screen.getByRole('checkbox', { name: 'Play vs AI' }));
  switchAccount();
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Create Game' }));
  });
  expect(requests).toEqual([]);
  expect(screen.queryByText('Game screen')).toBeNull();
  expect(screen.getByText(/sign-in changed/i)).toBeVisible();
});

it('ignores an old seat after Axios observed a different session and the first player returned', async () => {
  respond();
  const send = api.defaults.adapter as import('axios').AxiosAdapter;
  api.defaults.adapter = async (config) => {
    const reply = await send(config);
    if (config.method === 'post') {
      switchAccount();
      await api.get('/users/profile');
      localStorage.setItem('token', first);
    }
    return reply;
  };
  await act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Join Game' }));
  });
  expect(requests).toEqual([
    ['/games/open/join', 'Bearer ' + first],
    ['/users/profile', 'Bearer ' + second],
  ]);
  expect(screen.queryByText('Game screen')).toBeNull();
  expect(screen.getByText(/sign-in changed/i)).toBeVisible();
});

it.each(['Join Game', 'Cancel'])(
  'does not refresh another player’s private rooms when %s times out',
  async (label) => {
    jest.useFakeTimers();
    const send = api.defaults.adapter as import('axios').AxiosAdapter;
    let finish!: () => void;
    const pending = new Promise<void>((resolve) => {
      finish = resolve;
    });
    api.defaults.adapter = async (config) => {
      const response = await send(config);
      await pending;
      return response;
    };
    try {
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: label }));
      });
      expect(requests).toHaveLength(1);
      switchAccount();
      await act(async () => jest.advanceTimersByTimeAsync(30_000));
      expect(screen.getByRole('alert')).toHaveTextContent(/could not confirm/i);
      expect(mockRefresh).not.toHaveBeenCalled();
      await act(async () => finish());
      expect(mockRefresh).not.toHaveBeenCalled();
      expect(mockRemove).not.toHaveBeenCalled();
      expect(screen.queryByText('Game screen')).toBeNull();
    } finally {
      finish();
      jest.useRealTimers();
    }
  }
);

describe.each([
  ['Join Game', '/games/open/join'],
  ['Cancel', '/games/mine/leave'],
  ['Quick game', '/games'],
  ['Guided intro', '/games'],
])('viewer ownership of %s', (label, url) => {
  async function click() {
    const button =
      label === 'Guided intro'
        ? screen.getByTestId('guided-intro-button')
        : screen.getByRole('button', { name: label === 'Quick game' ? /^Easy D2/ : label });
    await act(async () => {
      fireEvent.click(button);
    });
  }

  function expectStopped() {
    expect(screen.queryByText('Game screen')).toBeNull();
    expect(mockRemove).not.toHaveBeenCalled();
    expect(mockRefresh).not.toHaveBeenCalled();
    expect(storeDifficultyCalibrationSession).not.toHaveBeenCalled();
    expect(screen.getByText(/sign-in changed/i)).toBeVisible();
  }

  it('does not send a different account’s request, even after opponent preparation', async () => {
    if (url === '/games')
      jest.mocked(prepareAIRequest).mockImplementationOnce(async () => switchAccount());
    else switchAccount();
    await click();
    expect(requests).toEqual([]);
    expectStopped();
  });

  it('does not post after another tab signs out', async () => {
    localStorage.removeItem('token');
    await click();
    expect(requests).toEqual([]);
    expectStopped();
  });

  it('checks again when Axios attaches credentials to the queued write', async () => {
    const interceptor = api.interceptors.request.use((config) => {
      switchAccount();
      return config;
    });
    try {
      await click();
      expect(requests).toEqual([]);
      expectStopped();
    } finally {
      api.interceptors.request.eject(interceptor);
    }
  });

  it('ignores a successful response after switching accounts', async () => {
    respond(switchAccount);
    await click();
    expect(requests).toEqual([[url, 'Bearer ' + first]]);
    expectStopped();
  });

  it('keeps a late failure from the old account out of the current lobby', async () => {
    respond(() => {
      switchAccount();
      throw new Error('Previous account failure');
    });
    await click();
    expect(requests).toEqual([[url, 'Bearer ' + first]]);
    expect(screen.queryByText(/previous account failure/i)).toBeNull();
    expectStopped();
  });

  it('accepts a renewal for the same player without repeating the write', async () => {
    respond(() => localStorage.setItem('token', first.replace('initial', 'renewed')));
    await click();
    expect(requests).toEqual([[url, 'Bearer ' + first]]);
    if (label === 'Cancel') expect(mockRemove).toHaveBeenCalledWith('mine');
    else expect(screen.getByText('Game screen')).toBeVisible();
  });
});

describe('public join terms', () => {
  const clock = { type: 'rapid', initialTime: 600, increment: 0 };
  const joined = {
    id: 'open',
    player1Id: 'host',
    player2Id: 'first',
    maxPlayers: 2,
    boardType: 'square8',
    isRated: false,
    allowSpectators: true,
    status: 'waiting',
    timeControl: clock,
  };

  async function join(change: object, wait?: Promise<void>) {
    const send = api.defaults.adapter as import('axios').AxiosAdapter;
    api.defaults.adapter = async (config) => {
      const response = await send(config);
      response.data.data.game = { ...joined, ...change };
      await wait;
      return response;
    };
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Join Game' }));
    });
    expect(requests).toEqual([['/games/open/join', 'Bearer ' + first]]);
  }

  it.each([
    { status: 'cancelled' },
    { status: 'finished' },
    { boardType: 'hex8' },
    { maxPlayers: 3 },
    { isRated: true },
    { isRated: 'false' },
    { allowSpectators: false },
    { timeControl: { ...clock, initialTime: 60 } },
    { timeControl: { ...clock, increment: 5 } },
    { timeControl: null },
    { player1Id: 'other' },
    { player1Id: undefined, player1: { id: 'other' } },
  ])('stays in the lobby and refreshes the seat on a contradictory reply (%j)', async (change) => {
    await join(change);
    expect(screen.queryByText('Game screen')).toBeNull();
    expect(screen.getByRole('alert')).toHaveTextContent(/could not confirm your seat/i);
    expect(mockRefresh).toHaveBeenCalledTimes(1);
    expect(mockRefresh).toHaveBeenCalledWith('open');
    expect(mockRemove).not.toHaveBeenCalled();
  });

  it.each([
    { status: 'waiting' },
    { status: 'active' },
    { player1Id: undefined, player1: { id: 'host', username: 'New name' } },
  ])('accepts unchanged terms even if the game starts or the host renames (%j)', async (change) => {
    await join(change);
    expect(screen.getByText('Game screen')).toBeVisible();
    expect(mockRefresh).not.toHaveBeenCalled();
  });

  it('keeps the warning and refreshes again when a contradictory reply arrives late', async () => {
    jest.useFakeTimers();
    let finish!: () => void;
    const pending = new Promise<void>((resolve) => {
      finish = resolve;
    });
    try {
      await join({ isRated: true }, pending);
      await act(async () => jest.advanceTimersByTimeAsync(30_000));
      expect(mockRefresh).toHaveBeenCalledTimes(1);
      await act(async () => finish());
      expect(mockRefresh).toHaveBeenCalledTimes(2);
      expect(screen.queryByText('Game screen')).toBeNull();
      expect(screen.getByRole('alert')).toHaveTextContent(/could not confirm your seat/i);
      expect(requests).toHaveLength(1);
    } finally {
      jest.useRealTimers();
    }
  });
});

it.each(['other', 'first'])(
  'checks a numbered public join roster for %s before routing',
  async (player2Id) => {
    const game = { id: 'open', maxPlayers: 2, player1Id: 'host', player2Id };
    api.defaults.adapter = async (config) => {
      requests.push([config.url, config.headers.Authorization]);
      return {
        config,
        status: 200,
        statusText: 'OK',
        headers: {},
        data: { success: true, data: { game } },
      };
    };
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Join Game' }));
    });
    expect(requests).toEqual([['/games/open/join', 'Bearer ' + first]]);
    if (player2Id === 'first') {
      expect(screen.getByText('Game screen')).toBeVisible();
      expect(mockRefresh).not.toHaveBeenCalled();
    } else {
      expect(screen.queryByText('Game screen')).toBeNull();
      expect(screen.getByText(/could not confirm your seat/i)).toBeVisible();
      expect(mockRefresh).toHaveBeenCalledTimes(1);
      expect(mockRefresh).toHaveBeenCalledWith('open');
    }
  }
);

// Keep the real Axios response transforms, but hold the reply until after
// the lobby's first seat check. Nothing is sent outside the test.
it.each([
  ['Join Game', 'proxy', '<html>upstream unavailable</html>', true],
  ['Join Game', 'wrong room', '{"success":true,"data":{"game":{"id":"other"}}}', true],
  ['Join Game', 'wrong seat', '{"id":"open","player1Id":"host","player2Id":"other"}', true],
  ['Join Game', 'refusal', '{"success":false,"error":{"message":"full"}}', false],
  ['Cancel', 'proxy', '<html>upstream unavailable</html>', true],
  ['Cancel', 'truncated', '{"success":', true],
  ['Cancel', 'refusal', '{"success":false,"error":{"message":"closed"}}', false],
  ['Join Game', 'legacy refusal', '{"error":{"message":"closed"}}', false],
  ['Cancel', 'legacy refusal', '{"error":{"message":"closed"}}', false],
  ['Join Game', 'account change', '<html>upstream unavailable</html>', false],
  ['Cancel', 'account change', '<html>upstream unavailable</html>', false],
] as const)(
  'checks the seat after a late HTTP 200 for %s (%s)',
  async (label, mode, body, recheck) => {
    jest.useFakeTimers();
    if (original === undefined) delete api.defaults.adapter;
    else api.defaults.adapter = original;
    const room = label === 'Cancel' ? 'mine' : 'open';
    let finish!: () => void;
    const send = jest.spyOn(XMLHttpRequest.prototype, 'send').mockImplementation(function (
      this: XMLHttpRequest
    ) {
      finish = () => {
        Object.defineProperties(this, { status: { value: 200 }, responseText: { value: body } });
        this.dispatchEvent(new ProgressEvent('loadend'));
      };
    });
    try {
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: label }));
      });
      expect(send).toHaveBeenCalledTimes(1);
      await act(() => jest.advanceTimersByTimeAsync(30_000));
      expect(mockRefresh.mock.calls).toEqual([[room]]);
      if (mode === 'account change') switchAccount();
      await act(async () => finish());
      expect(mockRefresh.mock.calls).toEqual(recheck ? [[room], [room]] : [[room]]);
      expect(send).toHaveBeenCalledTimes(1);
      expect(screen.getByRole('alert')).toHaveTextContent(/could not confirm/i);
      expect(mockRemove).not.toHaveBeenCalled();
      expect(screen.queryByText('Game screen')).toBeNull();
    } finally {
      send.mockRestore();
      jest.useRealTimers();
    }
  }
);
