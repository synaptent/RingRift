/**
 * Tests for the sandbox AI move request transport, `tryRequestSandboxAIMove`
 * (src/client/sandbox/sandboxServiceMove.ts).
 *
 * How the three collaborators are controlled:
 * - fetch: every test installs a `jest.fn` on `globalThis.fetch`; no request leaves the
 *   process and nothing starts an AI. The original property is saved before each test and put
 *   back after it (in `afterEach`, whose restore does not depend on any assertion).
 * - availability: `getSandboxAIServiceAvailable` is wrapped, not replaced. The module is
 *   mocked so the export is a `jest.fn` that delegates to the REAL getter by default, and the
 *   real cache is reset before each test. The real getter cannot be made to return false (its
 *   only source, `isSandboxAIServiceAvailable`, returns true unconditionally), so the
 *   "not available" case overrides the wrapper's implementation inside that one test.
 * - timeout: jest modern fake timers. Expected timeout values are literals typed out after
 *   reading src/shared/utils/aiTimeouts.ts:11-16 (HIGH_LEVEL_TIMEOUT_MS: levels 7-10 are
 *   45_000/60_000/75_000/90_000), :18-21 (aiMoveTimeoutMs: the base is a floor) and :24-26
 *   (sandboxMoveTimeoutMs: base 30_000 plus a 7_000 margin) and confirmed by running.
 *
 * Mock-count assertions are made inside each test: tests/setup-core.ts:100-102 runs
 * `jest.clearAllMocks()` in a global `afterEach` before this file's own `afterEach`.
 *
 * Invalid move containers and malformed action lists must stop at the transport boundary.
 * The local rules engine still determines which candidate matches the service response.
 *
 * NOTE(owner): an array body that has a `move` property is accepted and mapped like an
 * object, and an array body without one gives null (run; src/client/sandbox/
 * sandboxServiceMove.ts:61-69). Likewise an array `searchStatsSummary` is returned as is
 * (run; :96-99), although the declared type is `Record<string, unknown> | null`.
 *
 * Only finite numbers are reported as played difficulty. An explicit conflicting or
 * malformed tier blocks automatic acceptance, even when a legal move is supplied.
 *
 * NOTE(owner): `evaluation` is the one field with no fallback: when the body has none, the
 * result still carries the key `evaluation` with value `undefined` (run; :83). Callers that
 * test `'evaluation' in result` cannot tell it from a present field.
 *
 * NOTE(owner): the "service not available" branch (:38-40) can only be reached in a test by
 * overriding the getter; the real getter returns true (src/client/utils/
 * aiServiceAvailability.ts:12-14), as asserted by the first control test below.
 */

import { moveMatchKey } from '../../src/shared/engine/serviceMove';
import { tryRequestSandboxAIMove } from '../../src/client/sandbox/sandboxServiceMove';
import * as availabilityModule from '../../src/client/utils/aiServiceAvailability';

jest.mock('../../src/client/utils/aiServiceAvailability', () => {
  const actual = jest.requireActual('../../src/client/utils/aiServiceAvailability');
  return {
    ...actual,
    getSandboxAIServiceAvailable: jest.fn(actual.getSandboxAIServiceAvailable),
  };
});

type Payload = Parameters<typeof tryRequestSandboxAIMove>[0];
type Result = Awaited<ReturnType<typeof tryRequestSandboxAIMove>>;
type Found = NonNullable<Result>;
type FetchInit = {
  method: string;
  headers: Record<string, string>;
  body: string;
  signal: AbortSignal;
};
type FakeResponse = { ok: boolean; json: jest.Mock<Promise<unknown>, []> };

const BASE = 'https://api.example.invalid/rr/api';
const URL_FOR_BASE = 'https://api.example.invalid/rr/api/games/sandbox/ai/move';

const STATE_FIXTURE = {
  board: { type: 'hex8', cells: [1, 2, { k: 'v' }] },
  phase: 'movement',
};

const PAYLOAD: Payload = {
  // Cast: the transport only JSON-stringifies `state`; a full serialized game state is not
  // needed to observe that, and a nested plain object is enough to compare the body.
  state: STATE_FIXTURE as unknown as Payload['state'],
  difficulty: 7,
  playerNumber: 2,
};

const MOVE = { id: 'move-1', type: 'move_stack', player: 2, from: { x: 0, y: 1 } };

// Cast: adds the optional Vite env slot that the client reads from the global object.
const runtime = globalThis as typeof globalThis & {
  __VITE_ENV__?: Record<string, string | undefined>;
};
// Cast: the jest.mock factory above replaced the export with a jest.fn.
const availability = availabilityModule.getSandboxAIServiceAvailable as jest.MockedFunction<
  typeof availabilityModule.getSandboxAIServiceAvailable
>;
const realAvailability = jest.requireActual<typeof availabilityModule>(
  '../../src/client/utils/aiServiceAvailability'
);

// File-owned records (not cleared by the global afterEach).
const callLog: string[] = [];
const consoleLog: string[] = [];
let fetchMock: jest.Mock;
let savedFetch: PropertyDescriptor | undefined;
let savedEnv: Record<string, string | undefined> | undefined;
let consoleSpies: jest.SpyInstance[] = [];

function installFetch(impl: (url: string, init: FetchInit) => unknown): jest.Mock {
  fetchMock = jest.fn((url: string, init: FetchInit) => {
    callLog.push('fetch');
    return impl(url, init);
  });
  // Cast: a fake with only the call signature the transport uses.
  globalThis.fetch = fetchMock as unknown as typeof fetch;
  return fetchMock;
}

/** Arguments of the n-th recorded fetch call. */
function fetchArgs(n: number): [string, FetchInit] {
  // Cast: the mock is only ever called by the transport with (url, init) of these types.
  return fetchMock.mock.calls[n] as [string, FetchInit];
}

const okResponse = (body: unknown): FakeResponse => ({
  ok: true,
  json: jest.fn(async () => body),
});

function installOk(body: unknown): jest.Mock {
  return installFetch(async () => okResponse(body));
}

/** A fetch that never settles by itself and rejects when its signal aborts. */
function installPendingFetch() {
  const pending: Array<{ init: FetchInit; resolve: (r: FakeResponse) => void }> = [];
  const mock = installFetch(
    (_url, init) =>
      new Promise<FakeResponse>((resolve, reject) => {
        pending.push({ init, resolve });
        init.signal.addEventListener(
          'abort',
          () => reject(new DOMException('aborted', 'AbortError')),
          { once: true }
        );
      })
  );
  return { mock, pending };
}

/** Run the transport and check the invariants that hold after every settled call. */
async function call(payload: Payload = PAYLOAD, parent?: AbortSignal): Promise<Result> {
  const result = await tryRequestSandboxAIMove(payload, parent);
  expect(jest.getTimerCount()).toBe(0);
  expect(consoleLog).toEqual([]);
  return result;
}

function found(result: Result): Found {
  if (result === null) throw new Error('expected a result, got null');
  return result;
}

async function callWith(
  overrides: Record<string, unknown>,
  payload: Payload = PAYLOAD
): Promise<Found> {
  installOk({ move: MOVE, ...overrides });
  const result = await call(payload);
  expect(fetchMock).toHaveBeenCalledTimes(1);
  return found(result);
}

/** Records add/remove of listeners on a parent signal into the shared call log. */
function watchParent(controller: AbortController) {
  const signal = controller.signal;
  const added: Array<{ type: string; listener: unknown; options: unknown }> = [];
  const removed: Array<{ type: string; listener: unknown; args: number }> = [];
  const realAdd = signal.addEventListener.bind(signal);
  const realRemove = signal.removeEventListener.bind(signal);
  // Casts: instance-level wrappers that forward to the real methods; the overload set of
  // EventTarget methods cannot be matched by a plain arrow function.
  signal.addEventListener = ((type: string, listener: EventListener, options?: unknown) => {
    callLog.push('add');
    added.push({ type, listener, options });
    // Cast: `options` is recorded as unknown; it is forwarded exactly as received.
    realAdd(type, listener, options as AddEventListenerOptions);
    // Cast: see the comment above the wrappers.
  }) as typeof signal.addEventListener;
  signal.removeEventListener = ((type: string, listener: EventListener, ...rest: unknown[]) => {
    callLog.push('remove');
    removed.push({ type, listener, args: 2 + rest.length });
    realRemove(type, listener);
    // Cast: see the comment above the wrappers.
  }) as typeof signal.removeEventListener;
  return { signal, added, removed };
}

beforeEach(() => {
  callLog.length = 0;
  consoleLog.length = 0;
  savedFetch = Object.getOwnPropertyDescriptor(globalThis, 'fetch');
  savedEnv = runtime.__VITE_ENV__;
  runtime.__VITE_ENV__ = { VITE_API_URL: BASE + '/' };
  realAvailability.resetSandboxAIServiceAvailabilityCache();
  availability.mockClear();
  availability.mockImplementation(realAvailability.getSandboxAIServiceAvailable);
  // `as const` narrows the level names to console method keys; it is not a type assertion.
  consoleSpies = (['error', 'warn', 'log', 'info', 'debug'] as const).map((level) =>
    jest.spyOn(console, level).mockImplementation((...args: unknown[]) => {
      consoleLog.push(`${level}: ${String(args[0])}`);
    })
  );
  jest.useFakeTimers();
});

afterEach(() => {
  try {
    expect(jest.getTimerCount()).toBe(0);
    expect(consoleLog).toEqual([]);
  } finally {
    jest.useRealTimers();
    consoleSpies.forEach((spy) => spy.mockRestore());
    if (savedFetch) Object.defineProperty(globalThis, 'fetch', savedFetch);
    // Cast: `fetch` is not optional on the global type; deleting needs an optional view.
    else delete (globalThis as { fetch?: unknown }).fetch;
    if (savedEnv) runtime.__VITE_ENV__ = savedEnv;
    else delete runtime.__VITE_ENV__;
    availability.mockImplementation(realAvailability.getSandboxAIServiceAvailable);
    realAvailability.resetSandboxAIServiceAvailabilityCache();
  }
});

describe('no request is made', () => {
  it('parent already aborted: null, fetch and availability untouched; control makes one request', async () => {
    installOk({ move: MOVE });
    const parent = new AbortController();
    parent.abort();
    expect(await call(PAYLOAD, parent.signal)).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
    expect(availability).not.toHaveBeenCalled();

    installOk({ move: MOVE });
    const live = new AbortController();
    expect(await call(PAYLOAD, live.signal)).not.toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('fetch deleted: null; control with fetch back makes one request', async () => {
    const mock = installOk({ move: MOVE });
    // Cast: `fetch` is not optional on the global type; deleting needs an optional view.
    delete (globalThis as { fetch?: unknown }).fetch;
    expect(typeof fetch).toBe('undefined');
    expect(await call()).toBeNull();
    expect(mock).not.toHaveBeenCalled();
    expect(availability).not.toHaveBeenCalled();

    installOk({ move: MOVE });
    expect(await call()).not.toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('fetch set to a non-function: null; control with a function makes one request', async () => {
    const mock = installOk({ move: MOVE });
    // Cast: deliberately the wrong type, to reach the `typeof fetch !== 'function'` guard.
    globalThis.fetch = 'not a function' as unknown as typeof fetch;
    expect(await call()).toBeNull();
    expect(mock).not.toHaveBeenCalled();
    expect(availability).not.toHaveBeenCalled();

    installOk({ move: MOVE });
    expect(await call()).not.toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('service not available: null, no request; control (real availability) makes one request', async () => {
    // The real getter is true (see header), so it can only be overridden for this test.
    expect(realAvailability.getSandboxAIServiceAvailable()).toBe(true);
    const mock = installOk({ move: MOVE });
    availability.mockImplementation(() => false);
    try {
      expect(await call()).toBeNull();
      expect(availability).toHaveBeenCalledTimes(1);
      expect(mock).not.toHaveBeenCalled();
    } finally {
      availability.mockImplementation(realAvailability.getSandboxAIServiceAvailable);
    }

    installOk({ move: MOVE });
    expect(await call()).not.toBeNull();
    expect(availability).toHaveBeenCalledTimes(2);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe('the request', () => {
  it('makes exactly one POST with the payload as JSON and its own signal', async () => {
    installOk({ move: MOVE });
    const parent = new AbortController();
    await call(PAYLOAD, parent.signal);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchArgs(0);
    expect(url).toBe('https://api.example.invalid/rr/api/games/sandbox/ai/move');
    expect(url).toBe(URL_FOR_BASE);
    expect(init.method).toBe('POST');
    expect(init.headers).toEqual({ 'Content-Type': 'application/json' });
    expect(Object.keys(init.headers)).toEqual(['Content-Type']);
    expect(Object.keys(init).sort()).toEqual(['body', 'headers', 'method', 'signal']);
    expect(typeof init.body).toBe('string');
    expect(JSON.parse(init.body)).toEqual({
      state: { board: { type: 'hex8', cells: [1, 2, { k: 'v' }] }, phase: 'movement' },
      difficulty: 7,
      playerNumber: 2,
    });
    expect(init.signal).toBeInstanceOf(AbortSignal);
    expect(init.signal).not.toBe(parent.signal);
  });

  it('uses its own signal when there is no parent, and the default base is /api', async () => {
    runtime.__VITE_ENV__ = {};
    installOk({ move: MOVE });
    await call();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchArgs(0);
    expect(url).toBe('/api/games/sandbox/ai/move');
    expect(init.signal).toBeInstanceOf(AbortSignal);
  });
});

describe('response handling', () => {
  it('ok: false gives null and the body is never read', async () => {
    const response = { ok: false, json: jest.fn(async () => ({ move: MOVE })) };
    installFetch(async () => response);
    expect(await call()).toBeNull();
    expect(response.json).not.toHaveBeenCalled();
  });

  it('a json() that rejects gives null', async () => {
    const response = {
      ok: true,
      json: jest.fn(async () => {
        throw new SyntaxError('bad json');
      }),
    };
    installFetch(async () => response);
    expect(await call()).toBeNull();
    expect(response.json).toHaveBeenCalledTimes(1);
  });

  const arrayWithMove = Object.assign([], { move: MOVE });
  const nullBodies: Array<{ label: string; body: unknown }> = [
    { label: 'null', body: null },
    { label: 'a string', body: 'abc' },
    { label: 'a number', body: 42 },
    { label: 'zero', body: 0 },
    { label: 'true', body: true },
    { label: 'an empty array', body: [] },
    { label: 'an empty object', body: {} },
    { label: 'move null', body: { move: null } },
    { label: 'move undefined', body: { move: undefined } },
    { label: 'move 0', body: { move: 0 } },
    { label: 'move empty string', body: { move: '' } },
    { label: 'move false', body: { move: false } },
    {
      // Not JSON, but json() is mocked here: a function carrying a truthy `move` property must
      // still be rejected by the `typeof raw !== 'object'` guard.
      label: 'a function with a move property',
      body: Object.assign(() => undefined, { move: MOVE }),
    },
  ];
  it.each(nullBodies)('a body of $label gives null', async ({ body }) => {
    installOk(body);
    expect(await call()).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('a body with a move gives the result object', async () => {
    const result = await callWith({});
    expect(result).not.toBeNull();
    expect(result?.move).toBe(MOVE);
  });

  it('an array body WITH a move property is accepted like an object (not validated)', async () => {
    installOk(arrayWithMove);
    const result = await call();
    expect(result).not.toBeNull();
    expect(result?.move).toBe(MOVE);
  });

  it.each([
    { label: 'a string', move: 'x' },
    { label: 'a number', move: 5 },
    { label: 'true', move: true },
    { label: 'an array', move: [] },
    { label: 'missing actor', move: { type: 'skip_placement' } },
    { label: 'missing type', move: { player: 2 } },
  ])('malformed move container: $label', async ({ move }) => {
    installOk({ move });
    expect(await call()).toBeNull();
  });

  const point = { x: 0, y: 1, z: null };
  const formedLines = [{ player: 2, positions: [point] }];
  it.each([
    { type: 'process_line', formedLines: [null] },
    { type: 'choose_line_option', formedLines: 'x' },
    { type: 'process_line', formedLines: [{ positions: 3 }] },
    { type: 'choose_line_option', formedLines, collapsedMarkers: 'ab' },
    { type: 'process_line', formedLines, collapsedMarkers: {} },
    { type: 'choose_territory_option', disconnectedRegions: [null] },
    { type: 'choose_territory_option', disconnectedRegions: 'x' },
    { type: 'choose_territory_option', disconnectedRegions: [{ spaces: {} }] },
    { type: 'recovery_slide', collapsePositions: 5 },
    { type: 'recovery_slide', collapsePositions: [null] },
    { type: 'recovery_slide', extractionStacks: 5 },
    { type: 'recovery_slide', extractionStacks: ['1,2', {}] },
  ])('malformed move list in $type (case $#)', async (fields) => {
    installOk({ move: { ...MOVE, ...fields } });
    expect(await call()).toBeNull();
  });

  it.each([
    { type: 'choose_territory_option', disconnectedRegions: [{ spaces: [{ x: -1, y: 0, z: 1 }] }] },
    { type: 'process_line', formedLines, collapsedMarkers: null },
    { type: 'choose_line_option', formedLines, collapsedMarkers: [point] },
    { type: 'choose_territory_option', disconnectedRegions: [{ spaces: [point] }] },
    { type: 'recovery_slide', collapsePositions: [point], extractionStacks: ['1,2'] },
    { type: 'skip_placement', formedLines: null, disconnectedRegions: null },
  ])('preserves matching keys next to malformed move cases for $type', async (fields) => {
    const move = { ...MOVE, ...fields };
    const key = moveMatchKey(move as unknown as Found['move']);
    const result = await callWith({ move });
    expect(result.move).toBe(move);
    expect(moveMatchKey(result.move)).toBe(key);
  });
});

describe('result mapping', () => {
  const FULL_BODY = {
    move: MOVE,
    evaluation: { score: -0.25, pv: ['a', 'b'] },
    thinkingTimeMs: 1234,
    aiType: 'neural_mcts',
    difficulty: 7,
    heuristicProfileId: 'balanced_v2',
    useNeuralNet: true,
    nnModelId: 'nn-hex8-2p',
    nnCheckpoint: 'ckpt-0042.pt',
    nnueCheckpoint: 'nnue-0007.bin',
    fallbackReason: 'neural_net_unavailable',
    modelId: 'model-xyz',
    evalMode: 'hybrid',
    simulationBudget: 800,
    device: 'cpu',
    searchStatsSummary: { nodes: 5000, depth: 6 },
  };

  // Typed against the declared result type, so a field added to or removed from the return
  // type is a compile error here; the table has one entry per declared key (16).
  const FIELD_KIND: Record<keyof Found, string> = {
    move: 'passthrough',
    evaluation: 'passthrough',
    thinkingTimeMs: 'number',
    aiType: 'conditional text',
    difficulty: 'conditional number',
    heuristicProfileId: 'text',
    useNeuralNet: 'boolean',
    nnModelId: 'text',
    nnCheckpoint: 'text',
    nnueCheckpoint: 'text',
    fallbackReason: 'derived',
    modelId: 'text',
    evalMode: 'text',
    simulationBudget: 'number',
    device: 'text',
    searchStatsSummary: 'object',
  };

  it('the field table covers every key of a full result', async () => {
    const result = await callWith({ ...FULL_BODY });
    expect(Object.keys(FIELD_KIND)).toHaveLength(16);
    expect(Object.keys(FIELD_KIND).sort()).toEqual(Object.keys(result).sort());
  });

  it('maps a full body to the full result', async () => {
    const result = await callWith({ ...FULL_BODY });
    expect(result).toEqual({
      move: { id: 'move-1', type: 'move_stack', player: 2, from: { x: 0, y: 1 } },
      evaluation: { score: -0.25, pv: ['a', 'b'] },
      thinkingTimeMs: 1234,
      aiType: 'neural_mcts',
      difficulty: 7,
      heuristicProfileId: 'balanced_v2',
      useNeuralNet: true,
      nnModelId: 'nn-hex8-2p',
      nnCheckpoint: 'ckpt-0042.pt',
      nnueCheckpoint: 'nnue-0007.bin',
      fallbackReason: 'neural_net_unavailable',
      modelId: 'model-xyz',
      evalMode: 'hybrid',
      simulationBudget: 800,
      device: 'cpu',
      searchStatsSummary: { nodes: 5000, depth: 6 },
    });
    expect(Object.keys(result).sort()).toEqual([
      'aiType',
      'device',
      'difficulty',
      'evalMode',
      'evaluation',
      'fallbackReason',
      'heuristicProfileId',
      'modelId',
      'move',
      'nnCheckpoint',
      'nnModelId',
      'nnueCheckpoint',
      'searchStatsSummary',
      'simulationBudget',
      'thinkingTimeMs',
      'useNeuralNet',
    ]);
    expect(result.move).toBe(MOVE);
    expect(result.searchStatsSummary).toBe(FULL_BODY.searchStatsSummary);
    expect(result.evaluation).toBe(FULL_BODY.evaluation);
  });

  it('maps a minimal body ({move} only): 14 keys, aiType and difficulty absent', async () => {
    installOk({ move: MOVE });
    const result = found(await call());
    expect(result).toEqual({
      move: { id: 'move-1', type: 'move_stack', player: 2, from: { x: 0, y: 1 } },
      evaluation: undefined,
      thinkingTimeMs: null,
      heuristicProfileId: null,
      useNeuralNet: null,
      nnModelId: null,
      nnCheckpoint: null,
      nnueCheckpoint: null,
      fallbackReason: null,
      modelId: null,
      evalMode: null,
      simulationBudget: null,
      device: null,
      searchStatsSummary: null,
    });
    expect(Object.keys(result).sort()).toEqual([
      'device',
      'evalMode',
      'evaluation',
      'fallbackReason',
      'heuristicProfileId',
      'modelId',
      'move',
      'nnCheckpoint',
      'nnModelId',
      'nnueCheckpoint',
      'searchStatsSummary',
      'simulationBudget',
      'thinkingTimeMs',
      'useNeuralNet',
    ]);
  });

  type TextField =
    | 'heuristicProfileId'
    | 'nnModelId'
    | 'nnCheckpoint'
    | 'nnueCheckpoint'
    | 'modelId'
    | 'evalMode'
    | 'device';
  const textFields: TextField[] = [
    'heuristicProfileId',
    'nnModelId',
    'nnCheckpoint',
    'nnueCheckpoint',
    'modelId',
    'evalMode',
    'device',
  ];
  const textInputs: Array<{ label: string; value: unknown; expected: string | null }> = [
    { label: 'a number', value: 7, expected: null },
    { label: 'zero', value: 0, expected: null },
    { label: 'null', value: null, expected: null },
    { label: 'an object', value: { a: 1 }, expected: null },
    { label: 'an array', value: ['x'], expected: null },
    { label: 'true', value: true, expected: null },
    { label: 'an empty string (a string, kept)', value: '', expected: '' },
    { label: 'a string', value: 'abc', expected: 'abc' },
  ];
  const textRows = textFields.flatMap((field) => textInputs.map((input) => ({ field, ...input })));
  it.each(textRows)('$field given $label gives $expected', async ({ field, value, expected }) => {
    const result = await callWith({ [field]: value });
    expect(result[field]).toBe(expected);
  });

  type NumberField = 'thinkingTimeMs' | 'simulationBudget';
  const numberInputs: Array<{ label: string; value: unknown; expected: number | null }> = [
    { label: "the string '5'", value: '5', expected: null },
    { label: 'NaN', value: NaN, expected: null },
    { label: 'Infinity', value: Infinity, expected: null },
    { label: '-Infinity', value: -Infinity, expected: null },
    { label: 'null', value: null, expected: null },
    { label: 'true', value: true, expected: null },
    { label: 'an object', value: {}, expected: null },
    { label: 'zero (kept)', value: 0, expected: 0 },
    { label: 'a negative (kept)', value: -3, expected: -3 },
    { label: 'a fraction (kept)', value: 2.5, expected: 2.5 },
  ];
  const numberFields: NumberField[] = ['thinkingTimeMs', 'simulationBudget'];
  const numberRows = numberFields.flatMap((field) =>
    numberInputs.map((input) => ({ field, ...input }))
  );
  it.each(numberRows)('$field given $label gives $expected', async ({ field, value, expected }) => {
    const result = await callWith({ [field]: value });
    expect(result[field]).toBe(expected);
  });

  const difficultyInputs: Array<{ label: string; value: unknown; expected: number | 'absent' }> = [
    { label: "the string '5'", value: '5', expected: 'absent' },
    { label: 'NaN', value: NaN, expected: 'absent' },
    { label: 'Infinity', value: Infinity, expected: 'absent' },
    { label: 'null', value: null, expected: 'absent' },
    { label: 'true', value: true, expected: 'absent' },
    { label: 'zero (kept)', value: 0, expected: 0 },
    { label: 'a negative (kept)', value: -3, expected: -3 },
    { label: 'a fraction (kept)', value: 2.5, expected: 2.5 },
  ];
  it.each(difficultyInputs)('difficulty given $label gives $expected', async (row) => {
    const result = await callWith({ difficulty: row.value });
    if (row.expected === 'absent') {
      expect('difficulty' in result).toBe(false);
      expect(Object.keys(result)).toHaveLength(14);
    } else {
      expect(result.difficulty).toBe(row.expected);
      expect(Object.keys(result)).toHaveLength(15);
    }
  });

  const aiTypeInputs: Array<{ label: string; value: unknown; present: boolean }> = [
    { label: 'a string', value: 'minimax', present: true },
    { label: 'an empty string (a string, kept)', value: '', present: true },
    { label: 'a number', value: 3, present: false },
    { label: 'null', value: null, present: false },
    { label: 'an object', value: {}, present: false },
  ];
  it.each(aiTypeInputs)('aiType given $label: present is $present', async (row) => {
    const result = await callWith({ aiType: row.value });
    expect('aiType' in result).toBe(row.present);
    if (row.present) expect(result.aiType).toBe(row.value);
    expect(Object.keys(result)).toHaveLength(row.present ? 15 : 14);
  });

  const neuralInputs: Array<{ label: string; value: unknown; expected: boolean | null }> = [
    { label: "the string 'true'", value: 'true', expected: null },
    { label: "the string 'false'", value: 'false', expected: null },
    { label: 'the number 1', value: 1, expected: null },
    { label: 'the number 0', value: 0, expected: null },
    { label: 'null', value: null, expected: null },
    { label: 'an object', value: {}, expected: null },
    { label: 'true (kept)', value: true, expected: true },
    { label: 'false (kept)', value: false, expected: false },
  ];
  it.each(neuralInputs)('useNeuralNet given $label gives $expected', async (row) => {
    const result = await callWith({ useNeuralNet: row.value });
    expect(result.useNeuralNet).toBe(row.expected);
  });

  const nonObjectSummaries: Array<{ label: string; value: unknown }> = [
    { label: 'null', value: null },
    { label: 'a string', value: 'stats' },
    { label: 'an empty string', value: '' },
    { label: 'a number', value: 5 },
    { label: 'zero', value: 0 },
    { label: 'true', value: true },
  ];
  it.each(nonObjectSummaries)('searchStatsSummary given $label gives null', async (row) => {
    const result = await callWith({ searchStatsSummary: row.value });
    expect(result.searchStatsSummary).toBeNull();
  });

  it('searchStatsSummary given an object returns that same object', async () => {
    const summary = { nodes: 12 };
    const result = await callWith({ searchStatsSummary: summary });
    expect(result.searchStatsSummary).toBe(summary);
  });

  it('searchStatsSummary given an array returns that same array (an array is an object)', async () => {
    const summary = [1, 2];
    const result = await callWith({ searchStatsSummary: summary });
    expect(result.searchStatsSummary).toBe(summary);
  });

  const evaluations: Array<{ label: string; value: unknown }> = [
    { label: 'an object', value: { score: 1 } },
    { label: 'a number', value: 0.5 },
    { label: 'null', value: null },
    { label: 'a string', value: 'good' },
  ];
  it.each(evaluations)('evaluation given $label is passed through unchanged', async (row) => {
    const result = await callWith({ evaluation: row.value });
    expect(result.evaluation).toBe(row.value);
    expect(Object.keys(result)).toContain('evaluation');
  });

  it('evaluation absent: the key is still present, with value undefined', async () => {
    installOk({ move: MOVE });
    const result = found(await call());
    expect(Object.keys(result)).toContain('evaluation');
    expect(result.evaluation).toBeUndefined();
  });

  it('a string difficulty is omitted from telemetry but still raises a mismatch', async () => {
    const result = await callWith({ difficulty: '3' });
    expect('difficulty' in result).toBe(false);
    expect(result.fallbackReason).toBe('difficulty_mismatch');
  });
});

describe('fallbackReason', () => {
  const rows: Array<{
    label: string;
    requested?: number;
    body: Record<string, unknown>;
    expected: string | null;
  }> = [
    {
      label: 'non-empty text alone',
      body: { fallbackReason: 'rate_limited' },
      expected: 'rate_limited',
    },
    {
      label: 'text beats fallbackUsed and a mismatch',
      body: { fallbackReason: 'rate_limited', fallbackUsed: true, difficulty: 3 },
      expected: 'rate_limited',
    },
    { label: 'empty text alone', body: { fallbackReason: '' }, expected: null },
    {
      label: 'empty text with fallbackUsed',
      body: { fallbackReason: '', fallbackUsed: true },
      expected: 'service_degraded',
    },
    {
      label: 'empty text with a mismatch',
      body: { fallbackReason: '', difficulty: 3 },
      expected: 'difficulty_mismatch',
    },
    {
      label: 'empty text with fallbackUsed and a mismatch',
      body: { fallbackReason: '', fallbackUsed: true, difficulty: 3 },
      expected: 'service_degraded',
    },
    { label: 'numeric text', body: { fallbackReason: 5 }, expected: 'service_degraded' },
    { label: 'null text', body: { fallbackReason: null }, expected: null },
    { label: 'object text', body: { fallbackReason: { a: 1 } }, expected: 'service_degraded' },
    {
      label: 'numeric text with fallbackUsed',
      body: { fallbackReason: 5, fallbackUsed: true },
      expected: 'service_degraded',
    },
    { label: 'fallbackUsed true', body: { fallbackUsed: true }, expected: 'service_degraded' },
    { label: "fallbackUsed 'true'", body: { fallbackUsed: 'true' }, expected: 'service_degraded' },
    { label: 'fallbackUsed 1', body: { fallbackUsed: 1 }, expected: 'service_degraded' },
    { label: 'fallbackUsed false', body: { fallbackUsed: false }, expected: null },
    {
      label: "fallbackUsed 'true' with a mismatch",
      body: { fallbackUsed: 'true', difficulty: 3 },
      expected: 'difficulty_mismatch',
    },
    {
      label: 'difficulty different (3 vs 7)',
      body: { difficulty: 3 },
      expected: 'difficulty_mismatch',
    },
    { label: 'difficulty equal (7 vs 7)', body: { difficulty: 7 }, expected: null },
    { label: 'difficulty absent', body: {}, expected: null },
    { label: 'difficulty NaN', body: { difficulty: NaN }, expected: 'difficulty_mismatch' },
    {
      label: 'difficulty Infinity',
      body: { difficulty: Infinity },
      expected: 'difficulty_mismatch',
    },
    {
      label: "difficulty the string '3'",
      body: { difficulty: '3' },
      expected: 'difficulty_mismatch',
    },
    { label: 'difficulty null', body: { difficulty: null }, expected: null },
    {
      label: 'matching full reply',
      body: { aiTier: 7, difficulty: 7, fallbackUsed: false, fallbackReason: null },
      expected: null,
    },
    { label: 'matching echo only', body: { aiTier: 7 }, expected: null },
    {
      label: 'legacy null fields',
      body: { aiTier: null, difficulty: null, fallbackUsed: null },
      expected: null,
    },
    { label: 'different echo alone', body: { aiTier: 3 }, expected: 'difficulty_mismatch' },
    {
      label: 'echo disagrees with service',
      body: { aiTier: 3, difficulty: 7 },
      expected: 'difficulty_mismatch',
    },
    {
      label: 'different level despite clean flag',
      body: { aiTier: 7, difficulty: 3, fallbackUsed: false },
      expected: 'difficulty_mismatch',
    },
    { label: 'malformed echo', body: { aiTier: '7' }, expected: 'difficulty_mismatch' },
    { label: 'out of range', body: { difficulty: 11 }, expected: 'difficulty_mismatch' },
    {
      label: 'blank reason with flag',
      body: { fallbackReason: '  ', fallbackUsed: true },
      expected: 'service_degraded',
    },
    {
      label: 'malformed false flag',
      body: { fallbackUsed: 'false' },
      expected: 'service_degraded',
    },
    { label: 'malformed difficulty', body: { difficulty: true }, expected: 'difficulty_mismatch' },
    {
      label: 'difficulty 0 against requested 7',
      body: { difficulty: 0 },
      expected: 'difficulty_mismatch',
    },
    {
      label: 'difficulty 0 against requested 0',
      requested: 0,
      body: { difficulty: 0 },
      expected: null,
    },
    {
      label: 'difficulty 7 against requested 0',
      requested: 0,
      body: { difficulty: 7 },
      expected: 'difficulty_mismatch',
    },
    {
      label: 'fallbackUsed beats a mismatch',
      body: { fallbackUsed: true, difficulty: 3 },
      expected: 'service_degraded',
    },
    {
      label: 'fallbackUsed with equal difficulty',
      body: { fallbackUsed: true, difficulty: 7 },
      expected: 'service_degraded',
    },
  ];
  it.each(rows)('$label gives $expected', async (row) => {
    const payload: Payload = { ...PAYLOAD, difficulty: row.requested ?? 7 };
    const result = await callWith(row.body, payload);
    expect(result.fallbackReason).toBe(row.expected);
  });
});

describe('timeout', () => {
  const timeouts = [
    { difficulty: 1, ms: 37000 },
    { difficulty: 6, ms: 37000 },
    { difficulty: 7, ms: 52000 },
    { difficulty: 8, ms: 67000 },
    { difficulty: 9, ms: 82000 },
    { difficulty: 10, ms: 97000 },
  ];
  it.each(timeouts)(
    'difficulty $difficulty: aborted exactly at $ms ms, result null',
    async ({ difficulty, ms }) => {
      const { mock, pending } = installPendingFetch();
      let settled: Result | 'pending' = 'pending';
      const promise = tryRequestSandboxAIMove({ ...PAYLOAD, difficulty }).then((r) => {
        settled = r;
        return r;
      });
      expect(mock).toHaveBeenCalledTimes(1);
      const signal = pending[0].init.signal;
      expect(jest.getTimerCount()).toBe(1);

      await jest.advanceTimersByTimeAsync(ms - 1);
      expect(signal.aborted).toBe(false);
      expect(settled).toBe('pending');

      await jest.advanceTimersByTimeAsync(1);
      expect(signal.aborted).toBe(true);
      expect(await promise).toBeNull();
      expect(settled).toBeNull();
      expect(jest.getTimerCount()).toBe(0);
      expect(consoleLog).toEqual([]);
    }
  );

  it('a response that arrives after the timeout fired is discarded', async () => {
    installFetch(async () => ({
      ok: true,
      json: jest.fn(async () => {
        jest.advanceTimersByTime(52000);
        return { move: MOVE };
      }),
    }));
    expect(await call()).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it('a completed call leaves no timer that could abort its signal later', async () => {
    installOk({ move: MOVE });
    await call();
    const init = fetchArgs(0)[1];
    await jest.advanceTimersByTimeAsync(200000);
    expect(init.signal.aborted).toBe(false);
  });
});

describe('noncooperative transport', () => {
  it.each([
    ['fetch', 'timeout'],
    ['body', 'timeout'],
    ['fetch', 'exit'],
    ['body', 'exit'],
  ])('releases a stalled %s on %s before the reader finishes', async (stage, reason) => {
    const parent = new AbortController();
    const watched = watchParent(parent);
    let finish!: (value: unknown) => void;
    const stalled = new Promise((resolve) => {
      finish = resolve;
    });
    const json = jest.fn(() => stalled);
    installFetch(() => (stage === 'fetch' ? stalled : Promise.resolve({ ok: true, json })));
    const settled = jest.fn();
    void tryRequestSandboxAIMove(PAYLOAD, watched.signal).then(settled);
    await jest.advanceTimersByTimeAsync(51_999);
    expect(settled).not.toHaveBeenCalled();
    expect(json).toHaveBeenCalledTimes(stage === 'body' ? 1 : 0);
    if (reason === 'exit') parent.abort();
    await jest.advanceTimersByTimeAsync(reason === 'exit' ? 0 : 1);
    expect(fetchArgs(0)[1].signal.aborted).toBe(true);
    expect(settled).toHaveBeenCalledWith(null);
    expect(jest.getTimerCount()).toBe(0);
    expect(watched.removed).toHaveLength(1);
    expect(watched.removed[0].listener).toBe(watched.added[0].listener);

    // A late move must not be parsed or reach the replacement board.
    const late = okResponse({ move: MOVE });
    finish(stage === 'fetch' ? late : { move: MOVE });
    await jest.advanceTimersByTimeAsync(1);
    expect(late.json).not.toHaveBeenCalled();
    expect(settled).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe('parent abort', () => {
  it('aborting the parent while pending aborts the request signal and gives null', async () => {
    const parent = new AbortController();
    const { mock, pending } = installPendingFetch();
    const promise = tryRequestSandboxAIMove(PAYLOAD, parent.signal);
    expect(mock).toHaveBeenCalledTimes(1);
    const signal = pending[0].init.signal;
    expect(signal.aborted).toBe(false);
    expect(jest.getTimerCount()).toBe(1);
    parent.abort();
    expect(signal.aborted).toBe(true);
    expect(await promise).toBeNull();
    expect(jest.getTimerCount()).toBe(0);
    expect(consoleLog).toEqual([]);
  });

  it('the abort listener is added once before fetch, removed after, and then inert', async () => {
    const parent = new AbortController();
    const watched = watchParent(parent);
    installOk({ move: MOVE });
    const result = await call(PAYLOAD, watched.signal);
    expect(result).not.toBeNull();
    expect(callLog).toEqual(['add', 'fetch', 'remove']);
    expect(watched.added).toHaveLength(1);
    expect(watched.added[0].type).toBe('abort');
    expect(watched.added[0].options).toEqual({ once: true });
    expect(watched.removed).toHaveLength(1);
    expect(watched.removed[0].type).toBe('abort');
    expect(watched.removed[0].args).toBe(2);
    expect(watched.removed[0].listener).toBe(watched.added[0].listener);

    const init = fetchArgs(0)[1];
    parent.abort();
    expect(init.signal.aborted).toBe(false);
  });

  it('the listener is removed on the non-ok, throwing and parent-abort paths too', async () => {
    const paths: Array<() => jest.Mock> = [
      () => installFetch(async () => ({ ok: false, json: jest.fn() })),
      () =>
        installFetch(() => {
          throw new Error('sync boom');
        }),
      () => installFetch(async () => Promise.reject(new Error('async boom'))),
    ];
    for (const install of paths) {
      callLog.length = 0;
      const parent = new AbortController();
      const watched = watchParent(parent);
      install();
      expect(await call(PAYLOAD, watched.signal)).toBeNull();
      expect(callLog).toEqual(['add', 'fetch', 'remove']);
    }

    callLog.length = 0;
    const parent = new AbortController();
    const watched = watchParent(parent);
    const { pending } = installPendingFetch();
    const promise = tryRequestSandboxAIMove(PAYLOAD, watched.signal);
    parent.abort();
    expect(await promise).toBeNull();
    expect(callLog).toEqual(['add', 'fetch', 'remove']);
    expect(pending).toHaveLength(1);
  });

  it('a response parsed after the parent aborted is discarded', async () => {
    const parent = new AbortController();
    installFetch(async () => ({
      ok: true,
      json: jest.fn(async () => {
        parent.abort();
        return { move: MOVE };
      }),
    }));
    expect(await call(PAYLOAD, parent.signal)).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe('failures', () => {
  it('a fetch that throws synchronously gives null and logs nothing', async () => {
    installFetch(() => {
      throw new Error('sync boom');
    });
    expect(await call()).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(consoleLog).toEqual([]);
  });

  it('a fetch that rejects gives null and logs nothing', async () => {
    installFetch(async () => Promise.reject(new TypeError('network down')));
    expect(await call()).toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(consoleLog).toEqual([]);
  });
});

describe('concurrent calls', () => {
  it('aborting the first parent does not affect the second call', async () => {
    const parentA = new AbortController();
    const parentB = new AbortController();
    const { mock, pending } = installPendingFetch();
    const first = tryRequestSandboxAIMove(PAYLOAD, parentA.signal);
    const secondMove = { ...MOVE, id: 'move-second', player: 1 };
    const second = tryRequestSandboxAIMove({ ...PAYLOAD, playerNumber: 1 }, parentB.signal);
    expect(mock).toHaveBeenCalledTimes(2);
    expect(pending[0].init.signal).not.toBe(pending[1].init.signal);
    expect(jest.getTimerCount()).toBe(2);

    parentA.abort();
    expect(pending[0].init.signal.aborted).toBe(true);
    expect(pending[1].init.signal.aborted).toBe(false);
    expect(await first).toBeNull();

    pending[1].resolve(okResponse({ move: secondMove, difficulty: 7 }));
    const result = await second;
    expect(result).not.toBeNull();
    expect(result?.move).toBe(secondMove);
    expect(result?.difficulty).toBe(7);
    expect(jest.getTimerCount()).toBe(0);
    expect(consoleLog).toEqual([]);
    expect(JSON.parse(pending[1].init.body)).toMatchObject({ playerNumber: 1 });
  });
});
