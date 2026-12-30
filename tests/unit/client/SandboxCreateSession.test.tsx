import { AxiosError } from 'axios';
import { act, renderHook } from '@testing-library/react';
import { toast } from 'react-hot-toast';
import { useGameLaunch } from '../../../src/client/hooks/useGameLaunch';
import {
  useSandboxGameLifecycle,
  type GameLifecycleDeps,
} from '../../../src/client/hooks/useSandboxGameLifecycle';
import api, { gameViewerSession } from '../../../src/client/services/api';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';

const mockNavigate = jest.fn();
jest.mock('react-router-dom', () => ({ useNavigate: () => mockNavigate }));
jest.mock('react-hot-toast', () => ({ toast: { error: jest.fn() } }));
jest.mock('../../../src/client/utils/aiOpponent', () => ({ checkOpponents: jest.fn() }));

const token = (id: string) => 'header.' + btoa(JSON.stringify({ userId: id })) + '.first';
const change = () => localStorage.setItem('token', token('other'));
const original = api.defaults.adapter;
const sent: unknown[] = [];
const local = jest.fn();
const notice = jest.fn();
const clearChoices = jest.fn();

function respond(afterSend?: () => void) {
  api.defaults.adapter = async (config) => {
    sent.push([config.url, config.headers.Authorization]);
    afterSend?.();
    return {
      config,
      status: 200,
      statusText: 'OK',
      headers: {},
      data: { data: { game: { id: 'room' } } },
    };
  };
}

async function start(clockEnabled = true) {
  const config: GameLifecycleDeps['config'] = {
    boardType: 'hex8',
    numPlayers: 2,
    playerTypes: ['human', 'ai'],
    aiDifficulties: [3, 4],
  };
  const { result } = renderHook(() => {
    const deps = {
      launch: useGameLaunch(),
      config,
      user: { id: 'viewer' },
      hasBoard: true,
      clockEnabled,
      timeControl: { initialTimeMs: 300000, incrementMs: 0 },
      initLocalSandboxEngine: local,
      setBackendSandboxError: notice,
      clearSandboxChoices: clearChoices,
      createSandboxInteractionHandler: jest.fn(),
      setSelected: jest.fn(),
      setValidTargets: jest.fn(),
      setLastLoadedScenario: jest.fn(),
    } as unknown as GameLifecycleDeps;
    return useSandboxGameLifecycle(deps);
  });
  await act(async () => result.current.actions.startGame(config));
}

beforeEach(() => {
  jest.clearAllMocks();
  sent.length = 0;
  localStorage.setItem('token', token('viewer'));
  jest.mocked(checkOpponents).mockResolvedValue('service');
  respond();
});
afterEach(() => {
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  localStorage.removeItem('token');
});

it.each(['opponent', 'queued', 'success', 'failure', 'sign-out', 're-entry'])(
  'keeps the current board and choices after an account change during %s',
  async (stage) => {
    if (stage === 'opponent')
      jest.mocked(checkOpponents).mockImplementationOnce(async () => {
        change();
        return 'service';
      });
    if (stage === 'success' || stage === 'failure')
      respond(() => {
        change();
        if (stage === 'failure') throw new Error('Lost reply');
      });
    if (stage === 'sign-out') respond(() => localStorage.removeItem('token'));
    if (stage === 're-entry')
      respond(() => {
        change();
        gameViewerSession('other');
        localStorage.setItem('token', token('viewer'));
      });
    const handle = api.interceptors.request.use((config) => {
      if (stage === 'queued') change();
      return config;
    });
    try {
      await start();
      expect(sent).toEqual(
        stage === 'opponent' || stage === 'queued' ? [] : [['/games', 'Bearer ' + token('viewer')]]
      );
      expect(mockNavigate).not.toHaveBeenCalled();
      expect(local).not.toHaveBeenCalled();
      expect(clearChoices).not.toHaveBeenCalled();
      expect(notice).toHaveBeenCalledWith(expect.stringMatching(/sign-in changed/i));
      expect(toast.error).toHaveBeenCalledTimes(1);
      expect(toast.error).toHaveBeenCalledWith(expect.stringMatching(/sign-in changed/i), {
        id: 'sandbox-account-changed',
      });
    } finally {
      api.interceptors.request.eject(handle);
    }
  }
);

it('accepts a renewed sign-in for the original viewer', async () => {
  respond(() => localStorage.setItem('token', token('viewer').replace('.first', '.next')));
  await start();
  expect(sent).toHaveLength(1);
  expect(mockNavigate).toHaveBeenCalledWith('/game/room');
  expect(local).not.toHaveBeenCalled();
});

it('keeps the local fallback for a lost response from the same account', async () => {
  respond(() => {
    throw new Error('Lost reply');
  });
  await start();
  expect(sent).toHaveLength(1);
  expect(local).toHaveBeenCalledTimes(1);
  expect(notice).toHaveBeenCalledWith(expect.stringMatching(/started local practice/i));
});

it('does not check credentials or send a request for clock-free practice', async () => {
  localStorage.removeItem('token');
  await start(false);
  expect(sent).toHaveLength(0);
  expect(local).toHaveBeenCalledTimes(1);
});

it('keeps the possible online clock visible after a timed-out local launch', async () => {
  respond(() => {
    throw new AxiosError('timeout', 'ECONNABORTED');
  });
  await start();
  expect(sent).toHaveLength(1);
  expect(local).toHaveBeenCalledTimes(1);
  expect(mockNavigate).not.toHaveBeenCalled();
  expect(notice).toHaveBeenLastCalledWith({ unconfirmedFor: 'viewer' });
  expect(toast.error).not.toHaveBeenCalled();
});

// Let the real adapter reject each status, without sending a network request.
async function rejectedLaunch(status: number, responseText: string) {
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  const send = jest.spyOn(XMLHttpRequest.prototype, 'send').mockImplementation(function (
    this: XMLHttpRequest
  ) {
    Object.defineProperties(this, {
      status: { value: status },
      responseText: { value: responseText },
    });
    this.dispatchEvent(new ProgressEvent('loadend'));
  });
  try {
    await start();
    expect(send).toHaveBeenCalledTimes(1);
    expect(local).toHaveBeenCalledTimes(1);
    expect(mockNavigate).not.toHaveBeenCalled();
  } finally {
    send.mockRestore();
  }
}

it.each([
  [
    400,
    'VALIDATION_INVALID_AI_CONFIG',
    'Started local practice. The server declined these game settings.',
  ],
  [400, 'VALIDATION_FAILED', 'Started local practice. The server declined these game settings.'],
  [422, undefined, 'Started local practice. The server declined these game settings.'],
  [
    429,
    'RATE_LIMIT_GAME_CREATE',
    'Started local practice. Too many online game requests. Try again later.',
  ],
] as const)(
  'does not report a running clock for a refused game (%s, %s)',
  async (status, code, expected) => {
    await rejectedLaunch(
      status,
      JSON.stringify({ success: false, error: { code, message: 'Private error detail' } })
    );
    expect(notice).toHaveBeenCalledTimes(1);
    expect(notice).toHaveBeenCalledWith(expected);
    expect(toast.error).toHaveBeenCalledTimes(1);
    expect(toast.error).toHaveBeenCalledWith(expected, {
      id: 'sandbox-local-fallback',
      duration: 8000,
    });
  }
);

it.each([
  [400, '<html>Bad request</html>'],
  [422, '{}'],
  [422, JSON.stringify({ error: { message: '   ' } })],
  [400, JSON.stringify({ success: true, error: { message: 'Ambiguous' } })],
  [429, ''],
  [500, JSON.stringify({ error: { code: 'VALIDATION_FAILED', message: 'Unexpected failure' } })],
  [503, 'Service unavailable'],
] as const)('keeps the clock warning for an unclear %s response', async (status, body) => {
  await rejectedLaunch(status, body);
  expect(notice).toHaveBeenCalledWith(expect.stringContaining('clock running'));
  expect(toast.error).toHaveBeenCalledTimes(1);
});

it.each([502, 504])('keeps viewer recovery for a %s even with a refusal body', async (status) => {
  await rejectedLaunch(
    status,
    JSON.stringify({ error: { code: 'RATE_LIMIT_GAME_CREATE', message: 'Try again later' } })
  );
  expect(notice).toHaveBeenLastCalledWith({ unconfirmedFor: 'viewer' });
  expect(toast.error).not.toHaveBeenCalled();
});
