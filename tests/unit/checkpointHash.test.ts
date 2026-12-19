import { hashGameStateSHA256, legacyCheckpointHash } from '../../src/shared/engine/core';
import { matchesCheckpoint, type CheckpointHash } from '../../src/server/services/checkpointHash';
import type { GameState } from '../../src/shared/types/game';

// The hashing itself is not under test (tests/unit/stateFingerprint.ringOrder.test.ts covers it
// with the real functions). Here the engine module is replaced by a factory exporting only the
// two functions checkpointHash.ts imports, returning the literals 'HASH-V2' and 'HASH-LEGACY'.
jest.mock('../../src/shared/engine/core', () => ({
  hashGameStateSHA256: jest.fn(),
  legacyCheckpointHash: jest.fn(),
}));

// NOTE(owner): callers found with `grep -rn "readStoredMove\|matchesCheckpoint" src` (before this
// file existed): src/server/game/GameSession.ts:568 and src/server/services/
// GamePersistenceService.ts:439. The only other test importing it is
// tests/unit/stateFingerprint.ringOrder.test.ts (with the real hashes).

// NOTE(owner): checked by reading src/server/services/checkpointHash.ts: a snapshot with no
// _stateHashVersion whose _stateHash equals the v2 hash is accepted at line 15 without looking at
// stacks (only the legacy hash path at lines 16-40 compares stacks). Pinned below.

const mV2 = hashGameStateSHA256 as jest.Mock;
const mLegacy = legacyCheckpointHash as jest.Mock;

type Ring = number[];

// matchesCheckpoint reads only board.stacks (a Map of key -> { rings }) of the replay state.
function stateWith(stacks: Record<string, Ring>): GameState {
  return {
    board: { stacks: new Map(Object.entries(stacks).map(([k, rings]) => [k, { rings }])) },
  } as unknown as GameState;
}

function replay(): GameState {
  return stateWith({ '1,2': [1, 2, 1], '3,4': [2] });
}

// A legacy (unversioned) snapshot whose stacks match replay() ring for ring.
function legacy(): CheckpointHash {
  return {
    _stateHash: 'HASH-LEGACY',
    board: {
      stacks: [
        ['1,2', { rings: [1, 2, 1] }],
        ['3,4', { rings: [2] }],
      ],
    },
  };
}

function legacyWith(stacks: unknown): CheckpointHash {
  return { _stateHash: 'HASH-LEGACY', board: { stacks } };
}

beforeEach(() => {
  mV2.mockReset().mockReturnValue('HASH-V2');
  mLegacy.mockReset().mockReturnValue('HASH-LEGACY');
});

describe('matchesCheckpoint: version gate', () => {
  it('accepts version 2 with the v2 hash', () => {
    expect(matchesCheckpoint({ _stateHash: 'HASH-V2', _stateHashVersion: 2 }, replay())).toBe(true);
  });

  it.each([[3], [1], [0], [-1], [2.5], [NaN]])(
    'refuses version %p even with the v2 hash',
    (version) => {
      expect(
        matchesCheckpoint({ _stateHash: 'HASH-V2', _stateHashVersion: version }, replay())
      ).toBe(false);
    }
  );

  it('refuses a string or null version (wrong type) even with the v2 hash', () => {
    for (const version of ['2', null]) {
      const saved = {
        _stateHash: 'HASH-V2',
        _stateHashVersion: version,
      } as unknown as CheckpointHash;
      expect(matchesCheckpoint(saved, replay())).toBe(false);
    }
  });

  it('accepts an unversioned snapshot holding the v2 hash, without looking at stacks', () => {
    expect(matchesCheckpoint({ _stateHash: 'HASH-V2' }, replay())).toBe(true);
  });

  it('refuses a snapshot with no hash at all', () => {
    expect(matchesCheckpoint({}, replay())).toBe(false);
  });
});

describe('matchesCheckpoint: v2 mismatch never falls back to the legacy hash', () => {
  it('refuses version 2 whose hash is the legacy hash even though the stacks match', () => {
    expect(matchesCheckpoint({ ...legacy(), _stateHashVersion: 2 }, replay())).toBe(false);
  });

  it('refuses version 2 with an unrelated hash', () => {
    expect(matchesCheckpoint({ _stateHash: 'OTHER', _stateHashVersion: 2 }, replay())).toBe(false);
  });
});

describe('matchesCheckpoint: legacy path', () => {
  it('accepts when every saved stack matches the replay ring for ring', () => {
    expect(matchesCheckpoint(legacy(), replay())).toBe(true);
  });

  it('accepts the entries in a different order than the replay map', () => {
    const saved = legacyWith([
      ['3,4', { rings: [2] }],
      ['1,2', { rings: [1, 2, 1] }],
    ]);
    expect(matchesCheckpoint(saved, replay())).toBe(true);
  });

  it('accepts empty saved stacks against an empty replay', () => {
    expect(matchesCheckpoint(legacyWith([]), stateWith({}))).toBe(true);
  });

  it('refuses a missing board, missing stacks and a board without stacks', () => {
    expect(matchesCheckpoint({ _stateHash: 'HASH-LEGACY' }, replay())).toBe(false);
    expect(matchesCheckpoint({ _stateHash: 'HASH-LEGACY', board: {} }, replay())).toBe(false);
    expect(
      matchesCheckpoint(
        { _stateHash: 'HASH-LEGACY', board: undefined } as unknown as CheckpointHash,
        replay()
      )
    ).toBe(false);
  });

  it('refuses a missing board even when the replay has no stacks', () => {
    expect(matchesCheckpoint({ _stateHash: 'HASH-LEGACY' }, stateWith({}))).toBe(false);
  });

  it('refuses stacks that are not an array', () => {
    expect(matchesCheckpoint(legacyWith({ '1,2': { rings: [1, 2, 1] } }), replay())).toBe(false);
    expect(
      matchesCheckpoint(
        legacyWith(new Map(Object.entries({ '1,2': { rings: [1] } }))),
        stateWith({ '1,2': [1] })
      )
    ).toBe(false);
    expect(matchesCheckpoint(legacyWith('1,2'), replay())).toBe(false);
    expect(matchesCheckpoint(legacyWith(null), replay())).toBe(false);
    expect(matchesCheckpoint(legacyWith(0), stateWith({}))).toBe(false);
  });

  it('refuses fewer entries than the replay', () => {
    expect(matchesCheckpoint(legacyWith([['1,2', { rings: [1, 2, 1] }]]), replay())).toBe(false);
    expect(matchesCheckpoint(legacyWith([]), replay())).toBe(false);
  });

  it('refuses more entries than the replay', () => {
    const saved = legacyWith([
      ['1,2', { rings: [1, 2, 1] }],
      ['3,4', { rings: [2] }],
      ['5,6', { rings: [1] }],
    ]);
    expect(matchesCheckpoint(saved, replay())).toBe(false);
    expect(matchesCheckpoint(saved, stateWith({ '1,2': [1, 2, 1], '3,4': [2], '5,6': [1] }))).toBe(
      true
    );
    expect(matchesCheckpoint(legacyWith([['1,2', { rings: [1] }]]), stateWith({}))).toBe(false);
  });

  it('refuses an entry that is not an array', () => {
    for (const entry of [{ '1,2': { rings: [1, 2, 1] } }, '1,2', null, 5]) {
      expect(matchesCheckpoint(legacyWith([entry, ['3,4', { rings: [2] }]]), replay())).toBe(false);
    }
  });

  it('refuses an entry of length 1 or 3', () => {
    expect(matchesCheckpoint(legacyWith([['1,2'], ['3,4', { rings: [2] }]]), replay())).toBe(false);
    expect(
      matchesCheckpoint(
        legacyWith([
          ['1,2', { rings: [1, 2, 1] }, 'extra'],
          ['3,4', { rings: [2] }],
        ]),
        replay()
      )
    ).toBe(false);
    expect(matchesCheckpoint(legacyWith([[], ['3,4', { rings: [2] }]]), replay())).toBe(false);
  });

  it('refuses a key that is not a string', () => {
    for (const key of [12, null, undefined, ['1,2'], { toString: () => '1,2' }]) {
      const saved = legacyWith([
        [key, { rings: [1, 2, 1] }],
        ['3,4', { rings: [2] }],
      ]);
      expect(matchesCheckpoint(saved, replay())).toBe(false);
    }
  });

  it('refuses a non-string key even when the replay map holds that same non-string key', () => {
    // Not a real state (replay keys are strings); it isolates the key-type clause, because the
    // map lookup alone would find the number 12.
    const state = {
      board: { stacks: new Map<unknown, { rings: number[] }>([[12, { rings: [1] }]]) },
    } as unknown as GameState;
    expect(matchesCheckpoint(legacyWith([[12, { rings: [1] }]]), state)).toBe(false);
    expect(matchesCheckpoint(legacyWith([['12', { rings: [1] }]]), stateWith({ '12': [1] }))).toBe(
      true
    );
  });

  it('refuses saved rings shorter than the replay even when the missing ring is undefined', () => {
    // Not a real state (rings are numbers); it isolates the length check, because an undefined
    // replay ring equals the undefined element past the end of the shorter saved array.
    const state = {
      board: { stacks: new Map([['1,2', { rings: [1, undefined] }]]) },
    } as unknown as GameState;
    expect(matchesCheckpoint(legacyWith([['1,2', { rings: [1] }]]), state)).toBe(false);
  });

  it('refuses the same key twice, with the count kept equal by dropping another entry', () => {
    const saved = legacyWith([
      ['1,2', { rings: [1, 2, 1] }],
      ['1,2', { rings: [1, 2, 1] }],
    ]);
    expect(matchesCheckpoint(saved, replay())).toBe(false);
  });

  it('refuses a repeated second key', () => {
    const saved = legacyWith([
      ['3,4', { rings: [2] }],
      ['3,4', { rings: [2] }],
    ]);
    expect(matchesCheckpoint(saved, replay())).toBe(false);
  });

  it('refuses a key the replay lacks', () => {
    const saved = legacyWith([
      ['1,2', { rings: [1, 2, 1] }],
      ['9,9', { rings: [2] }],
    ]);
    expect(matchesCheckpoint(saved, replay())).toBe(false);
  });

  it('refuses rings that are missing or not an array', () => {
    for (const second of [{}, { rings: null }, { rings: 'abc' }, { rings: { length: 1, 0: 2 } }]) {
      const saved = legacyWith([
        ['1,2', { rings: [1, 2, 1] }],
        ['3,4', second],
      ]);
      expect(matchesCheckpoint(saved, replay())).toBe(false);
    }
  });

  it('refuses an entry whose second element is null, undefined or a non-object', () => {
    for (const second of [null, undefined, 5, 'x']) {
      const saved = legacyWith([
        ['1,2', { rings: [1, 2, 1] }],
        ['3,4', second],
      ]);
      expect(matchesCheckpoint(saved, replay())).toBe(false);
    }
  });

  it('refuses a different ring count, shorter or longer', () => {
    expect(
      matchesCheckpoint(
        legacyWith([
          ['1,2', { rings: [1, 2] }],
          ['3,4', { rings: [2] }],
        ]),
        replay()
      )
    ).toBe(false);
    expect(
      matchesCheckpoint(
        legacyWith([
          ['1,2', { rings: [1, 2, 1, 1] }],
          ['3,4', { rings: [2] }],
        ]),
        replay()
      )
    ).toBe(false);
    expect(
      matchesCheckpoint(
        legacyWith([
          ['1,2', { rings: [1, 2, 1] }],
          ['3,4', { rings: [] }],
        ]),
        replay()
      )
    ).toBe(false);
  });

  it('refuses one ring value differing, first, middle and last', () => {
    for (const rings of [
      [2, 2, 1],
      [1, 1, 1],
      [1, 2, 2],
    ]) {
      const saved = legacyWith([
        ['1,2', { rings }],
        ['3,4', { rings: [2] }],
      ]);
      expect(matchesCheckpoint(saved, replay())).toBe(false);
    }
  });

  it('refuses the same rings in another order', () => {
    expect(
      matchesCheckpoint(
        legacyWith([
          ['1,2', { rings: [2, 1, 1] }],
          ['3,4', { rings: [2] }],
        ]),
        replay()
      )
    ).toBe(false);
  });

  it('refuses when only the last entry fails (every entry is checked, not just one)', () => {
    expect(
      matchesCheckpoint(
        legacyWith([
          ['1,2', { rings: [1, 2, 1] }],
          ['3,4', { rings: [1] }],
        ]),
        replay()
      )
    ).toBe(false);
  });

  it('compares rings with strict equality, so strings do not match numbers', () => {
    const saved = legacyWith([['1,2', { rings: ['1', '2'] }]]);
    expect(matchesCheckpoint(saved, stateWith({ '1,2': [1, 2] }))).toBe(false);
    expect(
      matchesCheckpoint(legacyWith([['1,2', { rings: [1, 2] }]]), stateWith({ '1,2': [1, 2] }))
    ).toBe(true);
  });
});

describe('matchesCheckpoint: legacy hash mismatch', () => {
  it('refuses an unversioned snapshot with another hash even though the stacks match', () => {
    expect(matchesCheckpoint({ ...legacy(), _stateHash: 'OTHER' }, replay())).toBe(false);
  });

  it('refuses an unversioned snapshot with no hash even though the stacks match', () => {
    const saved = { board: legacy().board } as CheckpointHash;
    expect(matchesCheckpoint(saved, replay())).toBe(false);
  });

  it('refuses an empty-string hash', () => {
    expect(matchesCheckpoint({ ...legacy(), _stateHash: '' }, replay())).toBe(false);
  });
});

describe('matchesCheckpoint: call discipline', () => {
  it('hashes the very state object it was given', () => {
    const state = replay();
    matchesCheckpoint({ _stateHash: 'HASH-V2', _stateHashVersion: 2 }, state);
    expect(mV2).toHaveBeenCalledTimes(1);
    expect(mV2.mock.calls[0][0]).toBe(state);
  });

  it('asks for the legacy hash of the same state object only on the legacy path', () => {
    const state = replay();
    matchesCheckpoint(legacy(), state);
    expect(mLegacy).toHaveBeenCalledTimes(1);
    expect(mLegacy.mock.calls[0][0]).toBe(state);
    mLegacy.mockClear();
    matchesCheckpoint({ _stateHash: 'HASH-V2', _stateHashVersion: 2 }, state);
    matchesCheckpoint({ _stateHash: 'HASH-V2' }, state);
    expect(mLegacy).not.toHaveBeenCalled();
  });

  it('calls neither hash function for an unsupported version', () => {
    matchesCheckpoint({ _stateHash: 'HASH-V2', _stateHashVersion: 3 }, replay());
    matchesCheckpoint({ _stateHash: 'HASH-LEGACY', _stateHashVersion: 0 }, replay());
    expect(mV2).not.toHaveBeenCalled();
    expect(mLegacy).not.toHaveBeenCalled();
  });

  it('does not ask for the legacy hash when a versioned snapshot misses the v2 hash', () => {
    matchesCheckpoint({ _stateHash: 'OTHER', _stateHashVersion: 2 }, replay());
    expect(mV2).toHaveBeenCalledTimes(1);
    expect(mLegacy).not.toHaveBeenCalled();
  });

  it('does not mutate the saved object or the state', () => {
    const saved = legacy();
    const state = replay();
    expect(matchesCheckpoint(saved, state)).toBe(true);
    expect(saved).toStrictEqual({
      _stateHash: 'HASH-LEGACY',
      board: {
        stacks: [
          ['1,2', { rings: [1, 2, 1] }],
          ['3,4', { rings: [2] }],
        ],
      },
    });
    expect(Array.from(state.board.stacks)).toStrictEqual([
      ['1,2', { rings: [1, 2, 1] }],
      ['3,4', { rings: [2] }],
    ]);
  });
});
