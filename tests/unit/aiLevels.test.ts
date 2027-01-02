import type { BoardType, RulesOptions } from '../../src/shared/types/game';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import {
  describeLevel,
  matchingTier,
  offeredLevels,
  readLevels,
} from '../../src/client/utils/aiLevels';
import { DIFFICULTY_DESCRIPTORS } from '../../src/client/utils/difficultyUx';

// The module does not export its Tier type; derive it from the function signature.
type LevelArg = Parameters<typeof describeLevel>[0];

// Deliberately wrong-typed tiers are built here, through one commented cast.
function tierOf(fields: Record<string, unknown>): LevelArg {
  // Cast: the tests feed values the Tier type forbids (strings for numbers, etc.) to pin the
  // runtime checks; only plain property reads happen on the object, so the shape lie is harmless.
  return fields as unknown as LevelArg;
}

// One place to build a board argument the BoardType union does not allow.
function oddBoard(name: string): BoardType {
  // Cast: only used to prove the query string is encoded; the value is never interpreted as a board.
  return name as BoardType;
}

type Row = Record<string, unknown>;
const row = (over: Row = {}): Row => ({
  board_type: 'square8',
  num_players: 2,
  difficulty: 5,
  availability: 'available',
  ...over,
});

describe('matchingTier', () => {
  test.each<[string, unknown]>([
    ['null', null],
    ['undefined', undefined],
    ['a string', 'x'],
    ['a number', 7],
    ['an empty object', {}],
    ['tiers null', { tiers: null }],
    ['tiers a string', { tiers: 'x' }],
    ['tiers an object, not an array', { tiers: {} }],
    ['tiers an empty array', { tiers: [] }],
  ])('unusable data (%s) gives undefined', (_name, data) => {
    expect(matchingTier(data, 'square8', 2, 5)).toBeUndefined();
  });

  test('an object keyed like an array is not accepted as tiers', () => {
    expect(matchingTier({ tiers: { 0: row(), length: 1 } }, 'square8', 2, 5)).toBeUndefined();
  });

  test('loose equality is not used: an object that prints as the board name does not match', () => {
    // Not reachable from JSON; pins the === on board_type (an == would accept it).
    const lookalike = { toString: () => 'square8' };
    expect(
      matchingTier({ tiers: [row({ board_type: lookalike })] }, 'square8', 2, 5)
    ).toBeUndefined();
  });

  test('exactly one matching row is returned by identity', () => {
    const hit = row();
    const other = row({ difficulty: 6 });
    expect(matchingTier({ tiers: [other, hit] }, 'square8', 2, 5)).toBe(hit);
    expect(matchingTier({ tiers: [hit, other] }, 'square8', 2, 5)).toBe(hit);
  });

  test('no match gives undefined', () => {
    expect(matchingTier({ tiers: [row({ difficulty: 6 })] }, 'square8', 2, 5)).toBeUndefined();
  });

  test.each<[number]>([[2], [3]])('%i duplicate rows give undefined', (n) => {
    const tiers = Array.from({ length: n }, () => row());
    expect(matchingTier({ tiers }, 'square8', 2, 5)).toBeUndefined();
  });

  test('duplicates among other rows still give undefined', () => {
    const tiers = [row({ difficulty: 1 }), row(), row({ difficulty: 2 }), row()];
    expect(matchingTier({ tiers }, 'square8', 2, 5)).toBeUndefined();
  });

  test.each<[string, Row]>([
    ['board_type', { board_type: 'hex8' }],
    ['num_players', { num_players: 3 }],
    ['difficulty', { difficulty: 6 }],
  ])('a row differing only in %s is not selected, the control is', (_field, differing) => {
    const control = row();
    const diff = row(differing);
    expect(matchingTier({ tiers: [diff] }, 'square8', 2, 5)).toBeUndefined();
    expect(matchingTier({ tiers: [control] }, 'square8', 2, 5)).toBe(control);
    expect(matchingTier({ tiers: [diff, control] }, 'square8', 2, 5)).toBe(control);
  });

  test.each<[string, Row]>([
    ['num_players as the string "2"', { num_players: '2' }],
    ['difficulty as the string "5"', { difficulty: '5' }],
    ['board_type differing only in case', { board_type: 'Square8' }],
  ])('strict equality: %s does not match', (_name, over) => {
    expect(matchingTier({ tiers: [row(over)] }, 'square8', 2, 5)).toBeUndefined();
  });

  test.each<[string, unknown]>([
    ['null', null],
    ['undefined', undefined],
    ['a number', 7],
    ['a string', 'square8'],
    ['an empty array', []],
  ])('a junk row (%s) among tiers is skipped and the valid row is still found', (_name, junk) => {
    const hit = row();
    expect(matchingTier({ tiers: [junk, hit] }, 'square8', 2, 5)).toBe(hit);
    expect(matchingTier({ tiers: [junk] }, 'square8', 2, 5)).toBeUndefined();
  });

  test('the row is returned whatever else it holds (extra keys kept, availability not required)', () => {
    // NOTE(owner): matchingTier does not validate that a matched row has `availability`
    // (src/client/utils/aiLevels.ts:20-26 only compares the three match fields); a row without it is
    // returned and describeLevel then prints status 'Unknown'. Pinned here; not changed.
    const bare = { board_type: 'hex8', num_players: 4, difficulty: 1, extra: { a: 1 } };
    const found = matchingTier({ tiers: [bare] }, 'hex8', 4, 1);
    expect(found).toBe(bare);
    expect(found).toEqual({ board_type: 'hex8', num_players: 4, difficulty: 1, extra: { a: 1 } });
    expect(describeLevel(found).status).toBe('Unknown');
  });

  // BoardType has four members (src/shared/types/game.ts:1).
  test.each<[BoardType]>([['square8'], ['square19'], ['hex8'], ['hexagonal']])(
    'board %s is matched',
    (board) => {
      const hit = row({ board_type: board });
      const decoy = row({ board_type: 'other' });
      expect(matchingTier({ tiers: [decoy, hit] }, board, 2, 5)).toBe(hit);
    }
  );

  test('the input is not changed', () => {
    const data = { tiers: [row(), row({ difficulty: 6 }), null, 3] };
    const snapshot = JSON.parse(JSON.stringify(data));
    matchingTier(data, 'square8', 2, 5);
    expect(data).toEqual(snapshot);
    expect(data.tiers).toHaveLength(4);
  });
});

describe('readLevels', () => {
  // Cast: widens globalThis with the optional __VITE_ENV__ object the client env reader looks at
  // (src/client/utils/clientEnv.ts:3-7); same pattern as tests/unit/client/apiOrigin.test.ts.
  const runtime = globalThis as typeof globalThis & {
    __VITE_ENV__?: Record<string, string | undefined>;
  };
  const priorFetch = globalThis.fetch;
  const priorEnv = runtime.__VITE_ENV__;
  const BASE = 'https://api.example.invalid/rr/api';
  const HEALTH = BASE + '/games/sandbox/ai/ladder/health?';
  let fetchMock: jest.Mock;

  function install(mock: jest.Mock): void {
    // Cast: a jest.fn is not typed as the DOM fetch; the tests only use its call/return behaviour.
    globalThis.fetch = mock as unknown as typeof fetch;
  }

  beforeEach(() => {
    runtime.__VITE_ENV__ = { VITE_API_URL: BASE };
    fetchMock = jest.fn();
    install(fetchMock);
  });
  afterEach(() => {
    globalThis.fetch = priorFetch;
    if (priorEnv) runtime.__VITE_ENV__ = priorEnv;
    else delete runtime.__VITE_ENV__;
  });

  const okReply = (body: unknown) => ({ ok: true, json: jest.fn().mockResolvedValue(body) });

  test('level omitted: one call, exact URL, options exactly {signal, cache}', async () => {
    const ctl = new AbortController();
    fetchMock.mockResolvedValue(okReply({}));
    await readLevels('square8', 2, ctl.signal);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, options] = fetchMock.mock.calls[0];
    expect(url).toBe(HEALTH + 'boardType=square8&numPlayers=2');
    // Compare the signal as a boolean: jest crashes while printing a diff of an AbortSignal.
    expect(Object.keys(options).sort()).toEqual(['cache', 'signal']);
    expect(options.cache).toBe('no-store');
    expect(options.signal === ctl.signal).toBe(true);
  });

  test('level given: difficulty is appended last', async () => {
    const ctl = new AbortController();
    fetchMock.mockResolvedValue(okReply({}));
    await readLevels('square8', 2, ctl.signal, 5);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe(HEALTH + 'boardType=square8&numPlayers=2&difficulty=5');
  });

  test('level 0 is sent (the check is !== undefined)', async () => {
    fetchMock.mockResolvedValue(okReply({}));
    await readLevels('hex8', 3, new AbortController().signal, 0);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe(HEALTH + 'boardType=hex8&numPlayers=3&difficulty=0');
  });

  test.each<[BoardType, number, string]>([
    ['square8', 2, 'boardType=square8&numPlayers=2'],
    ['square19', 4, 'boardType=square19&numPlayers=4'],
    ['hex8', 3, 'boardType=hex8&numPlayers=3'],
    ['hexagonal', 2, 'boardType=hexagonal&numPlayers=2'],
  ])('board %s with %i players builds %s', async (board, count, query) => {
    fetchMock.mockResolvedValue(okReply({}));
    await readLevels(board, count, new AbortController().signal);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe(HEALTH + query);
  });

  // No BoardType member needs URL encoding (all four are lowercase letters and digits).
  test('a name needing encoding is encoded as form data', async () => {
    fetchMock.mockResolvedValue(okReply({}));
    await readLevels(oddBoard('a b&c'), 2, new AbortController().signal);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe(HEALTH + 'boardType=a+b%26c&numPlayers=2');
  });

  test.each<[number, number, string]>([
    [2.5, 2.5, 'boardType=square8&numPlayers=2.5&difficulty=2.5'],
    [-1, -3, 'boardType=square8&numPlayers=-1&difficulty=-3'],
  ])('count %f and level %f are sent as plain numbers', async (count, level, query) => {
    fetchMock.mockResolvedValue(okReply({}));
    await readLevels('square8', count, new AbortController().signal, level);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe(HEALTH + query);
  });

  test('without a configured base the relative /api path is used', async () => {
    delete runtime.__VITE_ENV__;
    fetchMock.mockResolvedValue(okReply({}));
    await readLevels('square8', 2, new AbortController().signal);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(fetchMock.mock.calls[0][0]).toBe(
      '/api/games/sandbox/ai/ladder/health?boardType=square8&numPlayers=2'
    );
  });

  test('ok:false rejects with the exact message and never reads the body', async () => {
    const json = jest.fn();
    fetchMock.mockResolvedValue({ ok: false, json });
    const failure = await readLevels('square8', 2, new AbortController().signal).catch((e) => e);
    expect(failure).toBeInstanceOf(Error);
    expect(failure instanceof Error && failure.message).toBe('AI status unavailable');
    expect(json).not.toHaveBeenCalled();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  test('ok:true resolves with exactly the parsed body (identity)', async () => {
    const body = { tiers: [] };
    const reply = okReply(body);
    fetchMock.mockResolvedValue(reply);
    const got = await readLevels('square8', 2, new AbortController().signal);
    expect(got).toBe(body);
    expect(reply.json).toHaveBeenCalledTimes(1);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  test('a null body is passed through', async () => {
    fetchMock.mockResolvedValue(okReply(null));
    await expect(readLevels('square8', 2, new AbortController().signal)).resolves.toBeNull();
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  test('a json() rejection propagates by identity, with no retry', async () => {
    const boom = new Error('bad json');
    fetchMock.mockResolvedValue({ ok: true, json: jest.fn().mockRejectedValue(boom) });
    const failure = await readLevels('square8', 2, new AbortController().signal).catch((e) => e);
    expect(failure).toBe(boom);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  test.each<[string, Error]>([
    ['a network failure', new TypeError('network down')],
    ['an abort error', new DOMException('aborted', 'AbortError')],
  ])('%s from fetch propagates by identity, with no retry', async (_name, err) => {
    fetchMock.mockRejectedValue(err);
    const failure = await readLevels('square8', 2, new AbortController().signal).catch((e) => e);
    expect(failure).toBe(err);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });
});

describe('describeLevel', () => {
  test.each<[string, string]>([
    ['available', 'Available'],
    ['unverified', 'Check at start'],
    ['missing_checkpoint', 'Model missing'],
    ['unconfigured', 'Not configured'],
    ['missing_profile', 'Unavailable'],
    ['quarantined', 'Unavailable'],
    ['checksum_mismatch', 'Unavailable'],
    ['load_failed', 'Unavailable'],
  ])('availability %s shows %s', (availability, text) => {
    expect(describeLevel(tierOf({ availability })).status).toBe(text);
  });

  test.each<[string, unknown]>([
    ['an empty string', ''],
    ['an unlisted string', 'offline'],
    ['a case variant', 'Available'],
    ['a number', 1],
    ['null', null],
    ['an object', {}],
  ])('availability %s shows Unknown', (_name, availability) => {
    expect(describeLevel(tierOf({ availability })).status).toBe('Unknown');
  });

  test('an undefined tier and a tier without availability show Unknown', () => {
    expect(describeLevel(undefined).status).toBe('Unknown');
    expect(describeLevel(tierOf({})).status).toBe('Unknown');
  });

  // Eight engines in the module's map; the dash is U+2014 (EM DASH).
  test.each<[string, string]>([
    ['random', 'Random'],
    ['heuristic', 'Heuristic'],
    ['minimax', 'Minimax'],
    ['descent', 'Descent'],
    ['mcts', 'MCTS'],
    ['gumbel_mcts', 'Gumbel MCTS'],
    ['brs', 'Best reply'],
    ['whole_turn', 'Whole-turn search'],
  ])('engine %s is shown as %s, with " + network" only for use_neural_net === true', (ai, name) => {
    expect(describeLevel(tierOf({ ai_type: ai, use_neural_net: true })).method).toBe(
      name + ' + network'
    );
    expect(describeLevel(tierOf({ ai_type: ai, use_neural_net: false })).method).toBe(name);
    expect(describeLevel(tierOf({ ai_type: ai })).method).toBe(name);
    expect(describeLevel(tierOf({ ai_type: ai, use_neural_net: 'true' })).method).toBe(name);
    expect(describeLevel(tierOf({ ai_type: ai, use_neural_net: 1 })).method).toBe(name);
  });

  test.each<[string, Record<string, unknown>]>([
    ['an unknown engine', { ai_type: 'quantum' }],
    ['an empty ai_type', { ai_type: '' }],
    ['no ai_type', {}],
    ['an unknown engine with use_neural_net true', { ai_type: 'quantum', use_neural_net: true }],
    ['use_neural_net true without an engine', { use_neural_net: true }],
    ['a case variant of an engine', { ai_type: 'MCTS' }],
  ])('%s shows the em dash (U+2014)', (_name, fields) => {
    expect(describeLevel(tierOf(fields)).method).toBe('—');
  });

  test('an undefined tier shows the em dash method and no time', () => {
    expect(describeLevel(undefined)).toEqual({ status: 'Unknown', method: '—', time: null });
  });

  test.each<[number, string]>([
    [1000, '1 s'],
    [1500, '1.5 s'],
    [250, '0.25 s'],
    [1, '0.001 s'],
    [100, '0.1 s'],
    [333, '0.333 s'],
    [9600, '9.6 s'],
    [60000, '60 s'],
  ])('think_time_ms %i prints %s', (ms, text) => {
    expect(describeLevel(tierOf({ think_time_ms: ms })).time).toBe(text);
  });

  test.each<[string, unknown]>([
    ['0', 0],
    ['negative', -5],
    ['NaN', NaN],
    ['Infinity', Infinity],
    ['-Infinity', -Infinity],
    ['a numeric string', '1000'],
    ['null', null],
    ['an object', {}],
  ])('think_time_ms %s gives null', (_name, ms) => {
    expect(describeLevel(tierOf({ think_time_ms: ms })).time).toBeNull();
  });

  test('a missing think_time_ms gives null', () => {
    expect(describeLevel(tierOf({ ai_type: 'mcts' })).time).toBeNull();
  });

  test('the result has exactly status, method and time', () => {
    expect(Object.keys(describeLevel(undefined)).sort()).toEqual(['method', 'status', 'time']);
    const full = tierOf({
      availability: 'available',
      ai_type: 'minimax',
      use_neural_net: true,
      think_time_ms: 2000,
    });
    expect(Object.keys(describeLevel(full)).sort()).toEqual(['method', 'status', 'time']);
    expect(describeLevel(full)).toEqual({
      status: 'Available',
      method: 'Minimax + network',
      time: '2 s',
    });
  });

  test.each<[Record<string, unknown>, { status: string; method: string; time: string | null }]>([
    [
      { availability: 'quarantined', ai_type: 'descent', think_time_ms: 500 },
      { status: 'Unavailable', method: 'Descent', time: '0.5 s' },
    ],
    [
      { availability: 'unverified', ai_type: 'gumbel_mcts', use_neural_net: true },
      { status: 'Check at start', method: 'Gumbel MCTS + network', time: null },
    ],
    [
      { availability: 'bogus', ai_type: 'random', think_time_ms: 1 },
      { status: 'Unknown', method: 'Random', time: '0.001 s' },
    ],
    [
      { availability: 'unconfigured', ai_type: 'nope', think_time_ms: 3000 },
      { status: 'Not configured', method: '—', time: '3 s' },
    ],
  ])('status, method and time are independent: %j', (fields, expected) => {
    expect(describeLevel(tierOf(fields))).toEqual(expected);
  });

  test('the input tier is not changed', () => {
    const tier = tierOf({
      availability: 'available',
      ai_type: 'mcts',
      use_neural_net: true,
      think_time_ms: 1500,
    });
    const snapshot = JSON.parse(JSON.stringify(tier));
    describeLevel(tier);
    expect(tier).toEqual(snapshot);
  });
});

describe('offeredLevels', () => {
  const rules = {
    scoring: 'multiplier',
    pointsTarget: 48,
    ringsPerPlayer: 24,
    territoryClaim: 'keep-a-stack',
  };
  const easy = (difficulty: number, player: string): Row =>
    row({ difficulty, ai_type: 'easy', rules, artifacts: { new_ladder: { player } } });
  const thirteen = [
    row({ difficulty: 1, ai_type: 'random' }),
    easy(2, 'best_of_6'),
    ...Array.from({ length: 11 }, (_, i) => easy(i + 3, i ? 'tree' : 'someone new')),
  ];
  // The new ladder plays only the rules it was measured with.
  const standard = { swapRuleEnabled: false, ...rules } as RulesOptions;

  test('gives as many levels as the service reports, with their own names', () => {
    const levels = offeredLevels({ tiers: [...thirteen].reverse() }, 'square8', 2, standard);
    expect(levels.map(({ id }) => id)).toEqual(Array.from({ length: 13 }, (_, i) => i + 1));
    expect(levels.slice(0, 4).map(({ name }) => name)).toEqual([
      'Beginner',
      'Newcomer',
      'Level 3',
      'Elite',
    ]);
  });

  test.each<[string, unknown, ReturnType<typeof rulesForNewGame>]>([
    ['no answer', null, standard],
    ['today’s ladder', { tiers: [row({ difficulty: 1 }), row({ difficulty: 2 })] }, standard],
    ['a gap', { tiers: thirteen.filter((r) => r.difficulty !== 7) }, standard],
    ['simple rules', { tiers: thirteen }, rulesForNewGame('square8', 2, { level: 'simple' })],
    ['skilled rules', { tiers: thirteen }, rulesForNewGame('square8', 2, { level: 'skilled' })],
    ['older rules', { tiers: thirteen }, rulesForNewGame('square8', 2, { classic: true })],
    ['joined sides', { tiers: thirteen }, rulesForNewGame('square8', 2, { edges: 'sides' })],
    ['expert rules', { tiers: thirteen }, rulesForNewGame('square8', 2, { level: 'expert' })],
  ])('keeps the usual ten: %s', (_name, data, wanted) => {
    expect(offeredLevels(data, 'square8', 2, wanted)).toBe(DIFFICULTY_DESCRIPTORS);
  });
});
