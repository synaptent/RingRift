import { act, fireEvent, render, screen, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { AxiosError } from 'axios';
import { MemoryRouter } from 'react-router-dom';
import { io } from 'socket.io-client';
import LobbyPage from '../../../src/client/pages/LobbyPage';
import api from '../../../src/client/services/api';
import {
  sendDifficultyCalibrationEvent,
  storeDifficultyCalibrationSession,
} from '../../../src/client/utils/difficultyCalibrationTelemetry';

jest.mock('../../../src/client/utils/difficultyCalibrationTelemetry', () => ({
  sendDifficultyCalibrationEvent: jest.fn(),
  storeDifficultyCalibrationSession: jest.fn(),
}));
import { prepareAIRequest } from '../../../src/client/utils/aiOpponent';

jest.mock('socket.io-client', () => ({ io: jest.fn() }));
jest.mock('../../../src/client/utils/aiOpponent', () => ({ prepareAIRequest: jest.fn() }));
jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'host', rating: 1500 } }),
}));
jest.mock('../../../src/client/components/AILevelAvailability', () => ({
  AILevelAvailability: () => null,
}));
const mockNavigate = jest.fn();
jest.mock('react-router-dom', () => ({
  ...jest.requireActual('react-router-dom'),
  useNavigate: () => mockNavigate,
}));

const original = api.defaults.adapter;
const privateRoom = {
  id: 'own-room',
  boardType: 'square8',
  status: 'waiting',
  playerCount: 1,
  maxPlayers: 2,
  player1Id: 'host',
  player1: { id: 'host', username: 'Host' },
  isRated: false,
  allowSpectators: false,
  inviteCode: 'abcdefgh',
  timeControl: { type: 'blitz', initialTime: 300, increment: 0 },
  createdAt: '2026-01-01T00:00:00Z',
};
const posts: string[] = [];
// The form creates a rated, ten-minute private game when AI is unchecked.
const confirmed = {
  ...privateRoom,
  isRated: true,
  timeControl: { ...privateRoom.timeControl, initialTime: 600 },
};
let createReply: unknown;
let created: unknown;
const reads: string[] = [];
let visible: 'waiting' | 'active' | undefined;
let outcome: 'invalid' | 'timeout' | 'refused' | 'success';
const button = (name: string) => screen.getByRole('button', { name });

beforeEach(async () => {
  jest.clearAllMocks();
  posts.length = reads.length = 0;
  created = undefined;
  createReply = confirmed;
  visible = undefined;
  outcome = 'invalid';
  localStorage.setItem('token', 'a.' + btoa(JSON.stringify({ userId: 'host' })) + '.b');
  (io as jest.Mock).mockReturnValue({
    connected: true,
    on: jest.fn(),
    off: jest.fn(),
    emit: jest.fn(),
    disconnect: jest.fn(),
    io: { on: jest.fn(), off: jest.fn() },
  });
  // Keep the real viewer checks and response parser. A private game never
  // appears in the public list, and the socket sends no notifications.
  api.defaults.adapter = async (config) => {
    const url = config.url ?? '';
    const response = { config, status: 200, statusText: 'OK', headers: {} };
    if (config.method === 'post') {
      posts.push(url);
      created = JSON.parse(config.data);
      if (outcome === 'timeout') throw new AxiosError('timeout', 'ECONNABORTED', config);
      if (outcome === 'refused') throw new Error('Unsupported time control');
      return {
        ...response,
        data: {
          success: true,
          data: { game: outcome === 'success' ? createReply : { id: '../invalid' } },
        },
      };
    }
    reads.push(url);
    const games =
      visible === 'waiting' && url === '/games'
        ? [privateRoom]
        : visible === 'active' && url.startsWith('/games/user/host?')
          ? [{ ...privateRoom, status: 'active', playerCount: 2, moveCount: 0 }]
          : [];
    return {
      ...response,
      data: {
        success: true,
        data: { games, pagination: { limit: 20, offset: 0, total: games.length } },
      },
    };
  };
  await act(async () => {
    render(
      <MemoryRouter>
        <LobbyPage />
      </MemoryRouter>
    );
  });
  reads.length = 0;
});

afterEach(() => {
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  localStorage.clear();
});

function openPrivateForm() {
  fireEvent.click(within(screen.getByRole('banner')).getByRole('button', { name: /Create Game/ }));
  const ai = screen.getByRole('checkbox', { name: 'Play vs AI' });
  if ((ai as HTMLInputElement).checked) fireEvent.click(ai);
  const field = screen.getByRole('checkbox', { name: /Private/ });
  if (!(field as HTMLInputElement).checked) fireEvent.click(field);
}

it.each(['waiting', 'active'] as const)(
  'recovers the %s room after a lost create response without another post',
  async (status) => {
    openPrivateForm();
    visible = status;
    outcome = status === 'waiting' ? 'timeout' : 'invalid';
    await act(async () => {
      fireEvent.click(button('Create Game'));
    });
    expect(screen.getByText(/Could not confirm the new game/i)).toBeVisible();
    expect(created).toMatchObject({ isPrivate: true });
    expect(created).not.toHaveProperty('aiOpponents');
    expect(mockNavigate).not.toHaveBeenCalled();
    fireEvent.click(button(status === 'waiting' ? 'Return to game' : 'Resume game'));
    expect(mockNavigate).toHaveBeenCalledWith('/game/own-room');
    expect(posts).toEqual(['/games']);
  }
);

it('can check again when the private room appears after the first refresh', async () => {
  openPrivateForm();
  await act(async () => {
    fireEvent.click(button('Create Game'));
  });
  expect(screen.queryByRole('button', { name: 'Return to game' })).toBeNull();
  visible = 'waiting';
  await act(async () => {
    fireEvent.click(button('Check for new game'));
  });
  expect(button('Return to game')).toBeEnabled();
  expect(posts).toEqual(['/games']);
  expect(mockNavigate).not.toHaveBeenCalled();
});

it('preserves a refused form and does not suggest a game was created', async () => {
  openPrivateForm();
  outcome = 'refused';
  await act(async () => {
    fireEvent.click(button('Create Game'));
  });
  expect(screen.getByText('Unsupported time control')).toBeVisible();
  expect(screen.getByRole('checkbox', { name: /Private/ })).toBeChecked();
  expect(screen.queryByRole('button', { name: 'Check for new game' })).toBeNull();
  expect(reads).toEqual([]);
  expect(posts).toEqual(['/games']);
});

it('leaves an opponent selection error alone before any post', async () => {
  jest.mocked(prepareAIRequest).mockRejectedValueOnce(new Error('Choose another opponent'));
  await act(async () => {
    fireEvent.click(screen.getByTestId('guided-intro-button'));
  });
  expect(screen.getByText('Choose another opponent')).toBeVisible();
  expect(screen.queryByRole('button', { name: 'Check for new game' })).toBeNull();
  expect(posts).toEqual([]);
  expect(reads).toEqual([]);
});

describe('creation reply matches the request', () => {
  async function submitForm() {
    outcome = 'success';
    await act(async () => {
      fireEvent.click(button('Create Game'));
    });
    expect(posts).toEqual(['/games']);
  }

  it.each([
    ['different creator', { player1Id: 'other', player1: { id: 'other' } }],
    ['conflicting host profile', { player1: { id: 'other' } }],
    [
      'creator in the second seat',
      { player1Id: 'other', player1: { id: 'other' }, player2Id: 'host' },
    ],
    ['empty host', { player1Id: null, player1: null }],
    ['another board', { boardType: 'hex8' }],
    ['extra seats', { maxPlayers: 4 }],
    ['different stakes', { isRated: false }],
    ['public admission', { allowSpectators: true }],
    ['different clock', { timeControl: privateRoom.timeControl }],
    ['unrequested human opponent', { player2Id: 'other' }],
    ['conflicting privacy flag', { isPrivate: false }],
    ['different increment', { timeControl: { ...confirmed.timeControl, increment: 10 } }],
    ['different clock type', { timeControl: { ...confirmed.timeControl, type: 'rapid' } }],
    ['unexpected start', { status: 'active' }],
    ['finished game', { status: 'completed' }],
  ] as const)('recovers after a valid ID with %s', async (_, change) => {
    openPrivateForm();
    visible = 'waiting';
    createReply = { ...confirmed, id: 'wrong-room', ...change };
    await submitForm();
    expect(mockNavigate).not.toHaveBeenCalled();
    expect(screen.getByText(/Could not confirm the new game/i)).toBeVisible();
    fireEvent.click(button('Return to game'));
    expect(mockNavigate).toHaveBeenCalledWith('/game/own-room');
    expect(posts).toEqual(['/games']);
  });

  it.each([
    { id: 'minimal' },
    { id: 'profile', player1: { id: 'host' } },
    { id: 'columns', player1Id: 'host', player2Id: null, player3Id: null, player4Id: null },
  ])('keeps the compatible $id reply', async (game) => {
    openPrivateForm();
    createReply = game;
    await submitForm();
    expect(mockNavigate).toHaveBeenCalledWith('/game/' + game.id);
    expect(reads).toEqual([]);
  });

  describe('calibration opponent confirmation', () => {
    const calibration = { isCalibrationGame: true, difficulty: 6 };
    const aiOpponents = { count: 1, difficulty: [6], mode: 'service' };
    const snapshot = { calibration, aiOpponents };
    async function start(gameState: unknown) {
      openPrivateForm();
      fireEvent.click(
        screen.getByRole('checkbox', { name: /Contribute to AI difficulty calibration/i })
      );
      fireEvent.change(screen.getByRole('combobox', { name: 'AI difficulty' }), {
        target: { value: '6' },
      });
      createReply = { ...confirmed, status: 'active', isRated: false, gameState };
      await submitForm();
      expect(created).toMatchObject({
        isCalibrationGame: true,
        calibrationDifficulty: 6,
        aiOpponents,
      });
    }

    it.each([
      ['another target', { ...snapshot, calibration: { ...calibration, difficulty: 4 } }],
      [
        'disabled calibration',
        { ...snapshot, calibration: { ...calibration, isCalibrationGame: false } },
      ],
      ['a different opponent', { ...snapshot, aiOpponents: { ...aiOpponents, difficulty: [8] } }],
      [
        'a local substitute',
        { ...snapshot, aiOpponents: { ...aiOpponents, mode: 'local_heuristic' } },
      ],
      ['a custom engine', { ...snapshot, aiOpponents: { ...aiOpponents, aiType: 'minimax' } }],
      ['a seat override', { ...snapshot, aiOpponents: { ...aiOpponents, aiTypes: ['random'] } }],
      ['a missing opponent', { ...snapshot, aiOpponents: { ...aiOpponents, count: 0 } }],
      ['an empty level list', { ...snapshot, aiOpponents: { ...aiOpponents, difficulty: [] } }],
      ['a nonnumeric tier', { calibration: { difficulty: '6' } }],
      ['a stale saved level', JSON.stringify({ aiOpponents: { difficulty: [2] } })],
      ['a broken snapshot', '{"calibration":'],
    ] as const)('recovers without recording a result for %s', async (_, state) => {
      visible = 'active';
      await start(state);
      expect(storeDifficultyCalibrationSession).not.toHaveBeenCalled();
      expect(sendDifficultyCalibrationEvent).not.toHaveBeenCalled();
      expect(mockNavigate).not.toHaveBeenCalled();
      expect(screen.getByText(/could not confirm the new game/i)).toBeVisible();
      expect(button('Resume game')).toBeVisible();
      expect(posts).toEqual(['/games']);
    });

    it.each([snapshot, JSON.stringify(snapshot), { calibration }, { aiOpponents }, {}])(
      'keeps matching and abbreviated replies (case %#)',
      async (state) => {
        await start(state);
        expect(storeDifficultyCalibrationSession).toHaveBeenCalledWith(
          confirmed.id,
          expect.objectContaining({ difficulty: 6 })
        );
        expect(sendDifficultyCalibrationEvent).toHaveBeenCalledWith(
          expect.objectContaining({ difficulty: 6 })
        );
        expect(mockNavigate).toHaveBeenCalledWith('/game/' + confirmed.id);
      }
    );

    it('keeps an ordinary game with an accepted local opponent outside calibration', async () => {
      openPrivateForm();
      fireEvent.click(screen.getByRole('checkbox', { name: 'Play vs AI' }));
      jest.mocked(prepareAIRequest).mockImplementationOnce(async (request) => {
        if (request.aiOpponents) request.aiOpponents.mode = 'local_heuristic';
      });
      createReply = {
        ...confirmed,
        status: 'active',
        isRated: false,
        gameState: { aiOpponents: { count: 1, difficulty: [5], mode: 'local_heuristic' } },
      };
      await submitForm();
      expect(created).toMatchObject({ aiOpponents: { mode: 'local_heuristic' } });
      expect(mockNavigate).toHaveBeenCalledWith('/game/' + confirmed.id);
      expect(storeDifficultyCalibrationSession).not.toHaveBeenCalled();
      expect(sendDifficultyCalibrationEvent).not.toHaveBeenCalled();
    });
  });

  it.each(['square8', 'hex8'])(
    'only records a calibration session for the requested board (reply %s)',
    async (boardType) => {
      openPrivateForm();
      fireEvent.click(
        screen.getByRole('checkbox', { name: /Contribute to AI difficulty calibration/i })
      );
      createReply = { ...confirmed, boardType, status: 'active', isRated: false };
      await submitForm();
      expect(created).toMatchObject({
        isCalibrationGame: true,
        boardType: 'square8',
        isRated: false,
      });
      const accepted = boardType === 'square8' ? 1 : 0;
      expect(storeDifficultyCalibrationSession).toHaveBeenCalledTimes(accepted);
      expect(sendDifficultyCalibrationEvent).toHaveBeenCalledTimes(accepted);
      expect(mockNavigate).toHaveBeenCalledTimes(accepted);
    }
  );
});

it('opens a confirmed game directly without reloading games', async () => {
  openPrivateForm();
  outcome = 'success';
  await act(async () => {
    fireEvent.click(button('Create Game'));
  });
  expect(mockNavigate).toHaveBeenCalledWith('/game/own-room');
  expect(posts).toEqual(['/games']);
  expect(reads).toEqual([]);
});

it('keeps an existing filter until the player asks to see the hidden room', async () => {
  fireEvent.change(screen.getByPlaceholderText(/creator name or game ID/i), {
    target: { value: 'different-room' },
  });
  openPrivateForm();
  visible = 'waiting';
  await act(async () => {
    fireEvent.click(button('Create Game'));
  });
  expect(screen.queryByRole('button', { name: 'Return to game' })).toBeNull();
  await act(async () => {
    fireEvent.click(button('Clear filters and check for new game'));
  });
  expect(button('Return to game')).toBeEnabled();
  expect(posts).toEqual(['/games']);
  expect(mockNavigate).not.toHaveBeenCalled();
});

it('does not re-read the previous viewer’s games after sign-out', async () => {
  openPrivateForm();
  await act(async () => {
    fireEvent.click(button('Create Game'));
  });
  reads.length = 0;
  localStorage.removeItem('token');
  await act(async () => {
    fireEvent.click(button('Check for new game'));
  });
  expect(reads).toEqual([]);
  expect(posts).toEqual(['/games']);
});

it.each(['guided intro', 'quick play'])(
  'recovers a lost %s reply without starting another AI game',
  async (kind) => {
    visible = 'active';
    outcome = 'timeout';
    await act(async () => {
      fireEvent.click(
        kind === 'guided intro'
          ? screen.getByTestId('guided-intro-button')
          : screen.getByRole('button', { name: /Easy D2/i })
      );
    });
    expect(button('Resume game')).toBeEnabled();
    expect(created).toHaveProperty('aiOpponents');
    expect(posts).toEqual(['/games']);
    expect(mockNavigate).not.toHaveBeenCalled();
  }
);
