import { act, renderHook } from '@testing-library/react';
import {
  guided,
  QUICK_START_PRESETS,
  type QuickStartPreset,
} from '../../../src/client/config/quickStartPresets';
import {
  useSandboxGameLifecycle,
  type GameLifecycleDeps,
} from '../../../src/client/hooks/useSandboxGameLifecycle';
import { checkOpponents } from '../../../src/client/utils/aiOpponent';

jest.mock('react-router-dom', () => ({
  ...jest.requireActual('react-router-dom'),
  useNavigate: () => jest.fn(),
}));
jest.mock('../../../src/client/utils/aiOpponent', () => ({
  checkOpponents: jest.fn().mockResolvedValue('service'),
}));

const checked = checkOpponents as jest.Mock;

async function start(presetId: string | QuickStartPreset, hasBoard: boolean) {
  const setSandboxMode = jest.fn();
  const configureOpponents = jest.fn();
  const initLocalSandboxEngine = jest.fn(() => ({
    configureOpponents,
    getGameState: () => ({ players: [] }),
  }));
  const setConfig = jest.fn();
  const base = {
    launch: {
      run: (task: (signal: AbortSignal) => Promise<void>) => task(new AbortController().signal),
      submitting: jest.fn(),
    },
    hasBoard,
    clockEnabled: false,
    timeControl: { initialTimeMs: 600000, incrementMs: 0 },
    config: {
      boardType: 'square8',
      numPlayers: 2,
      playerTypes: ['human', 'ai', 'ai', 'ai'],
      aiDifficulties: [4, 6, 4, 4],
    },
    user: null,
    setConfig,
    setSandboxMode,
    bestOfTwoActive: false,
    initLocalSandboxEngine,
  };
  // Every other dependency is a setter that these tests do not look at.
  const deps = new Proxy(base, {
    get: (target, key) => Reflect.get(target, key) ?? (key === 'user' ? null : jest.fn()),
  }) as unknown as GameLifecycleDeps;
  const preset =
    typeof presetId === 'object' ? presetId : QUICK_START_PRESETS.find((p) => p.id === presetId);
  if (!preset) throw new Error(`No preset ${presetId}`);

  const { result } = renderHook(() => useSandboxGameLifecycle(deps));
  await act(async () => result.current.actions.applyQuickStartPreset(preset));
  const rematch = async () => {
    base.bestOfTwoActive = true;
    base.config = setConfig.mock.calls[0][0];
    await act(async () => result.current.actions.rematch());
  };
  return {
    board: preset.config.boardType,
    initLocalSandboxEngine,
    setConfig,
    configureOpponents,
    setSandboxMode,
    rematch,
  };
}

describe.each([false, true])('quick-start computer levels (existing board %s)', (hasBoard) => {
  beforeEach(() => checked.mockClear());

  it.each(['learn-basics', 'learn-basics-hex8'])(
    '%s uses Best of two with hints and offers level 2 next',
    async (id) => {
      const { setConfig, configureOpponents, setSandboxMode, rematch } = await start(id, hasBoard);
      expect(checked).not.toHaveBeenCalled();
      expect(setSandboxMode).toHaveBeenCalledWith('beginner');
      expect(configureOpponents).toHaveBeenCalledWith(true, 'best_of_2');
      expect(setConfig).toHaveBeenCalledWith(
        expect.objectContaining({ aiDifficulties: [2, 2, 2, 2] })
      );
      await rematch();
      expect(configureOpponents).toHaveBeenNthCalledWith(2, true, 'best_of_2');
      expect(checked).not.toHaveBeenCalled();
    }
  );
  it.each(['square8', 'hex8', 'square10', 'square19', 'hexagonal'] as const)(
    'offers guided practice at every player count on %s',
    async (board) => {
      for (const n of [2, 3, 4]) {
        const { configureOpponents, setSandboxMode, initLocalSandboxEngine } = await start(
          guided('practice', board, n),
          hasBoard
        );
        expect(checked).not.toHaveBeenCalled();
        expect(configureOpponents).toHaveBeenCalledWith(true, 'best_of_2');
        expect(setSandboxMode).toHaveBeenCalledWith('beginner');
        expect(initLocalSandboxEngine).toHaveBeenCalledWith(
          expect.objectContaining({
            boardType: board,
            numPlayers: n,
            playerTypes: ['human', ...Array(n - 1).fill('ai')],
          })
        );
      }
    }
  );

  it('other presets keep the level the player chose', async () => {
    const { initLocalSandboxEngine } = await start('hex8-1h-1ai', hasBoard);
    expect(initLocalSandboxEngine).toHaveBeenCalledWith(
      expect.objectContaining({ aiDifficulties: [4, 6] })
    );
    expect(checked).toHaveBeenCalledWith(
      'hex8',
      2,
      [6],
      false,
      expect.anything(),
      hasBoard ? 'preset' : 'setup'
    );
  });
});
