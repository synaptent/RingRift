/**
 * Unit tests for useSandboxDiagnostics.
 *
 * Every collaborator (toast, state persistence, AI diagnostics) is mocked; the clipboard,
 * console and the trace global are replaced per test and restored afterwards.
 *
 * Call records live in arrays owned by this file (`log`, `consoleLogArgs`, `consoleErrorArgs`)
 * because the repository's global afterEach (tests/setup-core.ts:100-102) clears mock call
 * lists before a file-level afterEach runs.
 *
 * @jest-environment jsdom
 */

import { act, renderHook } from '@testing-library/react';
import { toast } from 'react-hot-toast';
import type { GameState } from '../../src/shared/types/game';
import type { SerializedGameState } from '../../src/shared/engine/contracts/serialization';
import defaultExport, { useSandboxDiagnostics } from '../../src/client/hooks/useSandboxDiagnostics';
import {
  buildTestFixtureFromGameState,
  exportGameStateToFile,
} from '../../src/client/sandbox/statePersistence';
import { getSandboxAiDiagnostics } from '../../src/client/sandbox/sandboxAiDiagnostics';

jest.mock('react-hot-toast', () => ({
  toast: { success: jest.fn(), error: jest.fn() },
}));
jest.mock('../../src/client/sandbox/statePersistence', () => ({
  buildTestFixtureFromGameState: jest.fn(),
  exportGameStateToFile: jest.fn(),
}));
jest.mock('../../src/client/sandbox/sandboxAiDiagnostics', () => ({
  getSandboxAiDiagnostics: jest.fn(),
}));

const toastSuccess = toast.success as unknown as jest.Mock; // mocked above; typed as jest.Mock for implementations
const toastError = toast.error as unknown as jest.Mock; // mocked above
// The three casts below: jest.mock above replaced these imports with jest.fn(), so the tests
// need the jest.Mock type to set return values and read calls.
const buildFixture = buildTestFixtureFromGameState as jest.Mock;
const exportToFile = exportGameStateToFile as jest.Mock;
const getDiagnostics = getSandboxAiDiagnostics as jest.Mock;

// Window.__RINGRIFT_SANDBOX_TRACE__ is declared in src/client/sandbox/sandboxAI.ts:204-208
// (`declare global`) as SandboxAITurnTraceEntry[]. The tests store plain literals and
// getter/cyclic values there, so go through a loose view of window.
type TraceWindow = { __RINGRIFT_SANDBOX_TRACE__?: unknown };
const traceWindow = window as unknown as TraceWindow; // test values are not real trace entries

// One shared, ordered record of every observable side effect.
let log: string[] = [];
let consoleLogArgs: unknown[][] = [];
let consoleErrorArgs: unknown[][] = [];
let consoleLogSpy: jest.SpyInstance;
let consoleErrorSpy: jest.SpyInstance;
let writeText: jest.Mock;

let originalClipboard: PropertyDescriptor | undefined;
let originalNavigator: PropertyDescriptor | undefined;

function setClipboard(value: unknown): void {
  Object.defineProperty(navigator, 'clipboard', { value, configurable: true, writable: true });
}

beforeEach(() => {
  log = [];
  consoleLogArgs = [];
  consoleErrorArgs = [];
  originalClipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  originalNavigator = Object.getOwnPropertyDescriptor(window, 'navigator');

  toastSuccess.mockImplementation((message: string) => {
    log.push(`toast.success:${message}`);
  });
  toastError.mockImplementation((message: string) => {
    log.push(`toast.error:${message}`);
  });
  buildFixture.mockReset();
  exportToFile.mockReset();
  getDiagnostics.mockReset();
  exportToFile.mockImplementation((_state: unknown, name: string) => {
    log.push(`export:${name}`);
  });
  consoleLogSpy = jest.spyOn(console, 'log').mockImplementation((...args: unknown[]) => {
    consoleLogArgs.push(args);
    log.push(`console.log:${String(args[0])}`);
  });
  consoleErrorSpy = jest.spyOn(console, 'error').mockImplementation((...args: unknown[]) => {
    consoleErrorArgs.push(args);
    log.push(`console.error:${String(args[0])}`);
  });
  writeText = jest.fn(async (text: string) => {
    log.push(`write:${text}`);
  });
  setClipboard({ writeText });
});

afterEach(() => {
  consoleLogSpy.mockRestore();
  consoleErrorSpy.mockRestore();
  if (originalNavigator) {
    Object.defineProperty(window, 'navigator', originalNavigator);
  }
  if (originalClipboard) {
    Object.defineProperty(navigator, 'clipboard', originalClipboard);
  } else {
    delete (navigator as unknown as { clipboard?: unknown }).clipboard; // remove the test-defined own property
  }
  delete traceWindow.__RINGRIFT_SANDBOX_TRACE__;
});

/**
 * The hook reads only `moveHistory.length` (exportScenarioJson) and passes the object on, so a
 * literal with just `moveHistory` stands in for a GameState.
 */
function makeState(moveCount: number): GameState {
  return { moveHistory: new Array(moveCount).fill({}) } as unknown as GameState; // narrow stand-in, see above
}

describe('useSandboxDiagnostics state and shape', () => {
  it('starts with the save dialog closed', () => {
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    expect(result.current.state.showSaveStateDialog).toBe(false);
  });

  it('setShowSaveStateDialog(true) opens the dialog', () => {
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    act(() => result.current.actions.setShowSaveStateDialog(true));
    expect(result.current.state.showSaveStateDialog).toBe(true);
  });

  it('setShowSaveStateDialog(false) closes it again', () => {
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    act(() => result.current.actions.setShowSaveStateDialog(true));
    act(() => result.current.actions.setShowSaveStateDialog(false));
    expect(result.current.state.showSaveStateDialog).toBe(false);
  });

  it('returns exactly the keys state and actions', () => {
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    expect(Object.keys(result.current).sort()).toEqual(['actions', 'state']);
  });

  it('state has exactly showSaveStateDialog', () => {
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    expect(Object.keys(result.current.state).sort()).toEqual(['showSaveStateDialog']);
  });

  it('actions has exactly the five action names', () => {
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    expect(Object.keys(result.current.actions).sort()).toEqual([
      'copyAiMeta',
      'copyAiTrace',
      'copyTestFixture',
      'exportScenarioJson',
      'setShowSaveStateDialog',
    ]);
  });

  it('default export is the named export', () => {
    expect(defaultExport).toBe(useSandboxDiagnostics);
  });
});

interface CopyCase {
  name: 'copyAiTrace' | 'copyAiMeta' | 'copyTestFixture';
  value: unknown;
  payload: string;
  label: string;
  okMessage: string;
  loggedMessage: string;
  errorLabel: string;
  errorMessage: string;
  /** Arrange the source so it yields `value`. */
  arrange: (value: unknown) => void;
  /** Arrange the source so it throws `error`. */
  arrangeThrow: (error: unknown) => void;
}

const copyCases: CopyCase[] = [
  {
    name: 'copyAiTrace',
    value: [{ step: 1 }],
    payload: '[\n  {\n    "step": 1\n  }\n]',
    label: 'Sandbox AI trace',
    okMessage: 'Sandbox AI trace copied to clipboard',
    loggedMessage: 'Sandbox AI trace logged to console (clipboard API unavailable).',
    errorLabel: 'Failed to export sandbox AI trace',
    errorMessage: 'Failed to export sandbox AI trace; see console for details.',
    arrange: (value) => {
      traceWindow.__RINGRIFT_SANDBOX_TRACE__ = value;
    },
    arrangeThrow: (error) => {
      Object.defineProperty(window, '__RINGRIFT_SANDBOX_TRACE__', {
        configurable: true,
        get() {
          throw error;
        },
      });
    },
  },
  {
    name: 'copyAiMeta',
    value: { lastAiType: 'minimax' },
    payload: '{\n  "lastAiType": "minimax"\n}',
    label: 'Sandbox AI metadata',
    okMessage: 'Sandbox AI metadata copied to clipboard',
    loggedMessage: 'Sandbox AI metadata logged to console (clipboard API unavailable).',
    errorLabel: 'Failed to export sandbox AI metadata',
    errorMessage: 'Failed to export sandbox AI metadata; see console for details.',
    arrange: (value) => {
      getDiagnostics.mockReturnValue(value);
    },
    arrangeThrow: (error) => {
      getDiagnostics.mockImplementation(() => {
        throw error;
      });
    },
  },
  {
    name: 'copyTestFixture',
    value: { name: 'fixture', turn: 3 },
    payload: '{\n  "name": "fixture",\n  "turn": 3\n}',
    label: 'Sandbox test fixture',
    okMessage: 'Sandbox test fixture copied to clipboard',
    loggedMessage: 'Sandbox test fixture logged to console (clipboard API unavailable).',
    errorLabel: 'Failed to export sandbox test fixture',
    errorMessage: 'Failed to export sandbox test fixture; see console for details.',
    arrange: (value) => {
      buildFixture.mockReturnValue(value);
    },
    arrangeThrow: (error) => {
      buildFixture.mockImplementation(() => {
        throw error;
      });
    },
  },
];

describe.each(copyCases)('$name', (c) => {
  const render = () => renderHook(() => useSandboxDiagnostics(makeState(0)));

  function expectStructuredExport() {
    const logged = consoleLogArgs[0][1];
    expect(logged).toStrictEqual(c.value);
    if (c.name === 'copyTestFixture') expect(logged).toBe(c.value);
    else expect(logged).not.toBe(c.value);
  }

  it('writes the two-space JSON to the clipboard then toasts success, in that order', async () => {
    c.arrange(c.value);
    const { result } = render();
    await act(async () => {
      await result.current.actions[c.name]();
    });
    expect(log).toEqual([`write:${c.payload}`, `toast.success:${c.okMessage}`]);
  });

  it('logs structured data and toasts "logged to console" when navigator.clipboard is undefined', async () => {
    c.arrange(c.value);
    setClipboard(undefined);
    const { result } = render();
    await act(async () => {
      await result.current.actions[c.name]();
    });
    expect(log).toEqual([`console.log:${c.label}`, `toast.success:${c.loggedMessage}`]);
    expect(consoleLogArgs).toHaveLength(1);
    expect(consoleLogArgs[0]).toHaveLength(2);
    expect(consoleLogArgs[0][0]).toBe(c.label);
    expectStructuredExport();
  });

  it('logs structured data when navigator.clipboard has no writeText', async () => {
    c.arrange(c.value);
    setClipboard({});
    const { result } = render();
    await act(async () => {
      await result.current.actions[c.name]();
    });
    expect(log).toEqual([`console.log:${c.label}`, `toast.success:${c.loggedMessage}`]);
    expect(consoleLogArgs[0]).toHaveLength(2);
    expectStructuredExport();
  });

  it('logs structured data when navigator is undefined', async () => {
    c.arrange(c.value);
    const { result } = render();
    // `navigator` resolves through window in jest-environment-jsdom; hide it only for the call.
    Object.defineProperty(window, 'navigator', {
      value: undefined,
      configurable: true,
      writable: true,
    });
    try {
      await act(async () => {
        await result.current.actions[c.name]();
      });
    } finally {
      if (originalNavigator) {
        Object.defineProperty(window, 'navigator', originalNavigator);
      }
    }
    expect(log).toEqual([`console.log:${c.label}`, `toast.success:${c.loggedMessage}`]);
    expect(consoleLogArgs[0]).toHaveLength(2);
    expectStructuredExport();
  });

  it('logs the error and toasts failure, without a success toast, when writeText rejects', async () => {
    c.arrange(c.value);
    const failure = new Error('clipboard denied');
    writeText.mockImplementation(async (text: string) => {
      log.push(`write:${text}`);
      throw failure;
    });
    const { result } = render();
    let outcome: PromiseSettledResult<void> | undefined;
    await act(async () => {
      [outcome] = await Promise.allSettled([result.current.actions[c.name]()]);
    });
    expect(outcome?.status).toBe('fulfilled');
    expect(log).toEqual([
      `write:${c.payload}`,
      `console.error:${c.errorLabel}`,
      `toast.error:${c.errorMessage}`,
    ]);
    expect(consoleErrorArgs).toHaveLength(1);
    expect(consoleErrorArgs[0]).toHaveLength(2);
    expect(consoleErrorArgs[0][0]).toBe(c.errorLabel);
    expect(consoleErrorArgs[0][1]).toBe(failure);
  });

  it('takes the same error path when its source throws', async () => {
    const failure = new Error('source exploded');
    c.arrangeThrow(failure);
    const { result } = render();
    let outcome: PromiseSettledResult<void> | undefined;
    await act(async () => {
      [outcome] = await Promise.allSettled([result.current.actions[c.name]()]);
    });
    expect(outcome?.status).toBe('fulfilled');
    expect(log).toEqual([`console.error:${c.errorLabel}`, `toast.error:${c.errorMessage}`]);
    expect(consoleErrorArgs[0]).toHaveLength(2);
    expect(consoleErrorArgs[0][1]).toBe(failure);
  });
});

// NOTE(owner): only copyAiTrace has a `typeof window === 'undefined'` early return
// (useSandboxDiagnostics.ts:97); copyAiMeta and copyTestFixture have none (the meta source
// guards itself at sandboxAiDiagnostics.ts:73). Beyond labels and sources, the three copy
// actions differ only in that guard and in copyTestFixture's null-state check (line 155).
// The early return is not tested: jsdom always defines window, and no test here removes it.
describe('AI console snapshots without a clipboard', () => {
  it('preserves the trace across later turns and buffer trimming', async () => {
    const trace = [
      { turn: 1, stats: { visits: 20 } },
      { turn: 2, stats: { visits: 50 } },
    ];
    traceWindow.__RINGRIFT_SANDBOX_TRACE__ = trace;
    setClipboard(undefined);
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    await act(async () => {
      await result.current.actions.copyAiTrace();
    });
    trace.push({ turn: 3, stats: { visits: 100 } });
    trace.splice(0, 1);
    trace[0].stats.visits = 60;
    expect(consoleLogArgs[0][1]).toStrictEqual([
      { turn: 1, stats: { visits: 20 } },
      { turn: 2, stats: { visits: 50 } },
    ]);
  });

  it('keeps the seat metadata when a later move updates the same store', async () => {
    const store = { 1: { modelId: 'first' }, 2: { searchStatsSummary: { depth: 4 } } };
    getDiagnostics.mockReturnValue(store);
    setClipboard({});
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    await act(async () => {
      await result.current.actions.copyAiMeta();
    });
    store[1] = { modelId: 'next' };
    store[2].searchStatsSummary.depth = 7;
    expect(consoleLogArgs[0][1]).toStrictEqual({
      1: { modelId: 'first' },
      2: { searchStatsSummary: { depth: 4 } },
    });
  });
});

describe('copyAiTrace specifics', () => {
  it('copies the literal [] when the trace global is undefined', async () => {
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    await act(async () => {
      await result.current.actions.copyAiTrace();
    });
    expect(log).toEqual(['write:[]', 'toast.success:Sandbox AI trace copied to clipboard']);
  });

  it('copies the literal [] when the trace global is null', async () => {
    traceWindow.__RINGRIFT_SANDBOX_TRACE__ = null;
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    await act(async () => {
      await result.current.actions.copyAiTrace();
    });
    expect(log).toEqual(['write:[]', 'toast.success:Sandbox AI trace copied to clipboard']);
  });

  it('logs the empty array itself when the global is undefined and there is no clipboard', async () => {
    setClipboard(undefined);
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    await act(async () => {
      await result.current.actions.copyAiTrace();
    });
    expect(log).toEqual([
      'console.log:Sandbox AI trace',
      'toast.success:Sandbox AI trace logged to console (clipboard API unavailable).',
    ]);
    expect(consoleLogArgs[0][1]).toEqual([]);
  });

  it('takes the error path when the trace cannot be serialised (a cycle)', async () => {
    const cyclic: Record<string, unknown> = {};
    cyclic.self = cyclic;
    traceWindow.__RINGRIFT_SANDBOX_TRACE__ = [cyclic];
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    await act(async () => {
      await result.current.actions.copyAiTrace();
    });
    expect(log).toEqual([
      'console.error:Failed to export sandbox AI trace',
      'toast.error:Failed to export sandbox AI trace; see console for details.',
    ]);
    expect(consoleErrorArgs[0][1]).toBeInstanceOf(TypeError);
  });
});

describe('null game state', () => {
  it('copyTestFixture toasts the no-game error and does nothing else', async () => {
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    await act(async () => {
      await result.current.actions.copyTestFixture();
    });
    expect(log).toEqual(['toast.error:No sandbox game is currently active.']);
    expect(buildFixture).not.toHaveBeenCalled();
    expect(consoleLogArgs).toEqual([]);
    expect(consoleErrorArgs).toEqual([]);
  });

  it('exportScenarioJson toasts the no-game error and does nothing else', () => {
    const { result } = renderHook(() => useSandboxDiagnostics(null));
    act(() => result.current.actions.exportScenarioJson());
    expect(log).toEqual(['toast.error:No sandbox game is currently active.']);
    expect(exportToFile).not.toHaveBeenCalled();
    expect(consoleLogArgs).toEqual([]);
    expect(consoleErrorArgs).toEqual([]);
  });
});

describe('copyTestFixture game state', () => {
  it('passes the same game-state object to buildTestFixtureFromGameState exactly once', async () => {
    const state = makeState(2);
    buildFixture.mockReturnValue({ name: 'fixture' });
    const { result } = renderHook(() => useSandboxDiagnostics(state));
    await act(async () => {
      await result.current.actions.copyTestFixture();
    });
    expect(buildFixture).toHaveBeenCalledTimes(1);
    expect(buildFixture.mock.calls[0]).toHaveLength(1);
    expect(buildFixture.mock.calls[0][0]).toBe(state);
  });

  it('does not read moveHistory (a state without it is still passed on)', async () => {
    const bare = {} as unknown as GameState; // deliberately lacks moveHistory
    buildFixture.mockReturnValue({ name: 'fixture' });
    const { result } = renderHook(() => useSandboxDiagnostics(bare));
    await act(async () => {
      await result.current.actions.copyTestFixture();
    });
    expect(buildFixture.mock.calls[0][0]).toBe(bare);
    expect(log).toEqual([
      'write:{\n  "name": "fixture"\n}',
      'toast.success:Sandbox test fixture copied to clipboard',
    ]);
  });
});

describe('exportScenarioJson', () => {
  it.each([
    [0, 'Sandbox Scenario - Turn 1'],
    [1, 'Sandbox Scenario - Turn 2'],
    [41, 'Sandbox Scenario - Turn 42'],
  ])('with %i moves in history exports as "%s" then toasts success', (moves, name) => {
    const state = makeState(moves);
    const { result } = renderHook(() => useSandboxDiagnostics(state));
    act(() => result.current.actions.exportScenarioJson());
    expect(log).toEqual([`export:${name}`, 'toast.success:Sandbox scenario JSON downloaded']);
  });

  it('passes the same state object to exportGameStateToFile exactly once', () => {
    const state = makeState(3);
    const { result } = renderHook(() => useSandboxDiagnostics(state));
    act(() => result.current.actions.exportScenarioJson());
    expect(exportToFile).toHaveBeenCalledTimes(1);
    expect(exportToFile.mock.calls[0]).toHaveLength(2);
    expect(exportToFile.mock.calls[0][0]).toBe(state);
    expect(exportToFile.mock.calls[0][1]).toBe('Sandbox Scenario - Turn 4');
  });

  it('exports the opening position too when it is known', () => {
    const state = makeState(3);
    const opening = { gameId: 'opening' } as SerializedGameState; // only passed on
    const { result } = renderHook(() => useSandboxDiagnostics(state, () => opening));
    act(() => result.current.actions.exportScenarioJson());
    expect(exportToFile).toHaveBeenCalledWith(state, 'Sandbox Scenario - Turn 4', opening);
  });

  it('logs the error and toasts failure, without success, when the export throws', () => {
    const failure = new Error('disk full');
    exportToFile.mockImplementation(() => {
      throw failure;
    });
    const { result } = renderHook(() => useSandboxDiagnostics(makeState(0)));
    act(() => result.current.actions.exportScenarioJson());
    expect(log).toEqual([
      'console.error:Failed to export sandbox scenario JSON',
      'toast.error:Failed to export sandbox scenario; see console for details.',
    ]);
    expect(consoleErrorArgs[0]).toHaveLength(2);
    expect(consoleErrorArgs[0][1]).toBe(failure);
  });

  // NOTE(owner): exportScenarioJson reads `gameState.moveHistory.length` (useSandboxDiagnostics.ts:192),
  // so a state without moveHistory goes to the error path, while buildTestFixtureFromGameState
  // handles `moveHistory === undefined` explicitly (statePersistence.ts:190-191). Whether such a
  // state can occur at runtime is not established.
  it('takes the error path when the state has no moveHistory', () => {
    const bare = {} as unknown as GameState; // deliberately lacks moveHistory
    const { result } = renderHook(() => useSandboxDiagnostics(bare));
    act(() => result.current.actions.exportScenarioJson());
    expect(log).toEqual([
      'console.error:Failed to export sandbox scenario JSON',
      'toast.error:Failed to export sandbox scenario; see console for details.',
    ]);
    expect(consoleErrorArgs[0][1]).toBeInstanceOf(TypeError);
    expect(exportToFile).not.toHaveBeenCalled();
  });
});

describe('callback identity across re-renders', () => {
  it('copyAiTrace and copyAiMeta keep their identity when the game state changes', () => {
    const { result, rerender } = renderHook(({ state }) => useSandboxDiagnostics(state), {
      initialProps: { state: makeState(0) },
    });
    const trace = result.current.actions.copyAiTrace;
    const meta = result.current.actions.copyAiMeta;
    rerender({ state: makeState(1) });
    expect(result.current.actions.copyAiTrace).toBe(trace);
    expect(result.current.actions.copyAiMeta).toBe(meta);
  });

  it('copyTestFixture changes identity when the game-state object changes', () => {
    const { result, rerender } = renderHook(({ state }) => useSandboxDiagnostics(state), {
      initialProps: { state: makeState(0) },
    });
    const before = result.current.actions.copyTestFixture;
    rerender({ state: makeState(0) });
    expect(result.current.actions.copyTestFixture).not.toBe(before);
  });

  it('exportScenarioJson changes identity when the game-state object changes', () => {
    const { result, rerender } = renderHook(({ state }) => useSandboxDiagnostics(state), {
      initialProps: { state: makeState(0) },
    });
    const before = result.current.actions.exportScenarioJson;
    rerender({ state: makeState(0) });
    expect(result.current.actions.exportScenarioJson).not.toBe(before);
  });

  it('copyTestFixture and exportScenarioJson keep identity when re-rendered with the same object', () => {
    const state = makeState(0);
    const { result, rerender } = renderHook(({ s }) => useSandboxDiagnostics(s), {
      initialProps: { s: state },
    });
    const fixture = result.current.actions.copyTestFixture;
    const exporter = result.current.actions.exportScenarioJson;
    rerender({ s: state });
    expect(result.current.actions.copyTestFixture).toBe(fixture);
    expect(result.current.actions.exportScenarioJson).toBe(exporter);
  });

  it('setShowSaveStateDialog keeps its identity across re-renders', () => {
    const { result, rerender } = renderHook(({ state }) => useSandboxDiagnostics(state), {
      initialProps: { state: makeState(0) },
    });
    const setter = result.current.actions.setShowSaveStateDialog;
    rerender({ state: makeState(1) });
    expect(result.current.actions.setShowSaveStateDialog).toBe(setter);
  });

  it('copyTestFixture uses the new state after a change, not the old one', async () => {
    const first = makeState(0);
    const second = makeState(5);
    buildFixture.mockReturnValue({ name: 'fixture' });
    const { result, rerender } = renderHook(({ state }) => useSandboxDiagnostics(state), {
      initialProps: { state: first },
    });
    rerender({ state: second });
    await act(async () => {
      await result.current.actions.copyTestFixture();
    });
    expect(buildFixture).toHaveBeenCalledTimes(1);
    expect(buildFixture.mock.calls[0][0]).toBe(second);
  });

  it('exportScenarioJson uses the new state after a change, not the old one', () => {
    const first = makeState(0);
    const second = makeState(5);
    const { result, rerender } = renderHook(({ state }) => useSandboxDiagnostics(state), {
      initialProps: { state: first },
    });
    rerender({ state: second });
    act(() => result.current.actions.exportScenarioJson());
    expect(exportToFile).toHaveBeenCalledTimes(1);
    expect(exportToFile.mock.calls[0][0]).toBe(second);
    expect(exportToFile.mock.calls[0][1]).toBe('Sandbox Scenario - Turn 6');
  });

  it('copyTestFixture reports no game after the state goes from an object to null', async () => {
    const { result, rerender } = renderHook(
      ({ state }: { state: GameState | null }) => useSandboxDiagnostics(state),
      // widen the initial prop type so rerender can pass null
      { initialProps: { state: makeState(0) as GameState | null } }
    );
    rerender({ state: null });
    await act(async () => {
      await result.current.actions.copyTestFixture();
    });
    expect(log).toEqual(['toast.error:No sandbox game is currently active.']);
    expect(buildFixture).not.toHaveBeenCalled();
  });
});
