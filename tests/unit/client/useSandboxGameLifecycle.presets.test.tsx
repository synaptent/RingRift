import { act, renderHook } from '@testing-library/react';
import { QUICK_START_PRESETS } from '../../../src/client/components/SandboxGameConfig';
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

async function start(presetId: string) {
  const initLocalSandboxEngine = jest.fn();
  const setConfig = jest.fn();
  const base = {
    launch: {
      run: (task: (signal: AbortSignal) => Promise<void>) => task(new AbortController().signal),
      submitting: jest.fn(),
    },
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
    initLocalSandboxEngine,
  };
  // Every other dependency is a setter that these tests do not look at.
  const deps = new Proxy(base, {
    get: (target, key) => Reflect.get(target, key) ?? (key === 'user' ? null : jest.fn()),
  }) as unknown as GameLifecycleDeps;
  const preset = QUICK_START_PRESETS.find((p) => p.id === presetId);
  if (!preset) throw new Error(`No preset ${presetId}`);

  const { result } = renderHook(() => useSandboxGameLifecycle(deps));
  await act(async () => result.current.actions.applyQuickStartPreset(preset));
  return { board: preset.config.boardType, initLocalSandboxEngine, setConfig };
}

describe('quick-start computer levels', () => {
  beforeEach(() => checked.mockClear());

  it.each(['learn-basics', 'learn-basics-hex8'])('%s starts at level 2', async (id) => {
    const { board, initLocalSandboxEngine, setConfig } = await start(id);
    expect(checked).toHaveBeenCalledWith(board, 2, [2], false, expect.anything());
    expect(initLocalSandboxEngine).toHaveBeenCalledWith(
      expect.objectContaining({ boardType: board, aiDifficulties: [2, 2] })
    );
    expect(setConfig).toHaveBeenCalledWith(
      expect.objectContaining({ aiDifficulties: [2, 2, 2, 2] })
    );
  });

  it('other presets keep the level the player chose', async () => {
    await start('hex8-1h-1ai');
    expect(checked).toHaveBeenCalledWith('hex8', 2, [6], false, expect.anything());
  });
});
