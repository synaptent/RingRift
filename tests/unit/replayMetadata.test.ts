import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import {
  readGameSnapshot,
  replayMetadata,
  replayOpponents,
} from '../../src/server/services/replayMetadata';

function deepFreeze<T>(value: T): T {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.freeze(value);
    Object.values(value as Record<string, unknown>).forEach(deepFreeze);
  }
  return value;
}

function score(n: number, eliminated = 0) {
  const seats = (v: number) => Object.fromEntries(Array.from({ length: n }, (_, i) => [i + 1, v]));
  return {
    ringsEliminated: seats(eliminated),
    territorySpaces: seats(0),
    ringsRemaining: seats(5),
  };
}

describe('readGameSnapshot', () => {
  it('returns {} for null and undefined (line 6)', () => {
    expect(readGameSnapshot(null)).toEqual({});
    expect(readGameSnapshot(undefined)).toEqual({});
  });

  it('returns an object as is, and parses a JSON string (lines 7, 10)', () => {
    const obj = { a: 1 };
    expect(readGameSnapshot(obj)).toBe(obj);
    expect(readGameSnapshot('{"a":1,"b":[2]}')).toEqual({ a: 1, b: [2] });
  });

  it.each([
    ['a string holding an array', '[1]'],
    ['a string holding a number', '5'],
    ['a string holding null', 'null'],
    ['a string holding a quoted string', '"x"'],
    ['an array value', [1]],
    ['a number value', 7],
    ['an empty string', ''] as [string, unknown],
  ])('rejects %s (lines 8-9)', (_label, input) => {
    if (input === '') {
      // '' is a string, so it reaches JSON.parse (line 7) rather than line 9.
      expect(() => readGameSnapshot(input)).toThrow(SyntaxError);
    } else {
      expect(() => readGameSnapshot(input)).toThrow('Invalid saved game snapshot');
    }
  });

  it('rejects other non-object values: boolean true and 0 (line 8)', () => {
    expect(() => readGameSnapshot(true)).toThrow('Invalid saved game snapshot');
    // 0 and false are not null/undefined, so they are refused rather than treated as empty.
    expect(() => readGameSnapshot(0)).toThrow('Invalid saved game snapshot');
    expect(() => readGameSnapshot(false)).toThrow('Invalid saved game snapshot');
  });

  it('lets malformed JSON escape as a raw SyntaxError (line 7)', () => {
    // NOTE(owner): malformed saved JSON is not mapped to 'Invalid saved game snapshot'; callers
    // see a raw SyntaxError from JSON.parse. Pinned as today's behaviour.
    expect(() => readGameSnapshot('{not json')).toThrow(SyntaxError);
  });
});

describe('replayMetadata: rules options', () => {
  const meta = (rulesOptions: unknown, extra: Record<string, unknown> = {}) =>
    replayMetadata({ status: 'active', gameState: { rulesOptions }, ...extra });

  it('copies turnProtocol only when it is explicit-v2 (line 29)', () => {
    expect(meta({ turnProtocol: 'explicit-v2' }).rulesOptions).toEqual({
      turnProtocol: 'explicit-v2',
    });
    expect(meta({ turnProtocol: 'legacy' }).rulesOptions).toBeUndefined();
  });

  it('copies departureProtocol only when r185-v1 AND turn protocol is explicit-v2 (lines 30-31)', () => {
    expect(
      meta({ turnProtocol: 'explicit-v2', departureProtocol: 'r185-v1' }).rulesOptions
    ).toEqual({ turnProtocol: 'explicit-v2', departureProtocol: 'r185-v1' });
    // explicit-v2 condition missing
    expect(meta({ departureProtocol: 'r185-v1' }).rulesOptions).toBeUndefined();
    expect(
      meta({ turnProtocol: 'legacy', departureProtocol: 'r185-v1' }).rulesOptions
    ).toBeUndefined();
    // protocol value not recognised
    expect(meta({ turnProtocol: 'explicit-v2', departureProtocol: 'r999' }).rulesOptions).toEqual({
      turnProtocol: 'explicit-v2',
    });
  });

  it('copies swapRuleEnabled only when boolean, including false (lines 32-33)', () => {
    expect(meta({ swapRuleEnabled: false }).rulesOptions).toEqual({ swapRuleEnabled: false });
    expect(meta({ swapRuleEnabled: true }).rulesOptions).toEqual({ swapRuleEnabled: true });
    expect(meta({ swapRuleEnabled: 'true' }).rulesOptions).toBeUndefined();
    expect(meta({ swapRuleEnabled: 1 }).rulesOptions).toBeUndefined();
  });

  it('copies the land target and the count of real moves, and no other values', () => {
    expect(meta({ territoryRules: 'land-target' }).rulesOptions).toEqual({
      territoryRules: 'land-target',
    });
    expect(meta({ landTarget: 'alone' }).rulesOptions).toEqual({ landTarget: 'alone' });
    expect(meta({ landTarget: 'other' }).rulesOptions).toBeUndefined();
    expect(meta({ landTarget: 'alone', landSpaces: 21 }).rulesOptions).toEqual({
      landTarget: 'alone',
      landSpaces: 21,
    });
    expect(meta({ landTarget: 'alone', landSpaces: '21' }).rulesOptions).toEqual({
      landTarget: 'alone',
    });
    expect(meta({ landSpaces: 21 }).rulesOptions).toEqual({ landSpaces: 21 });
    for (const territoryClaim of ['keep-a-stack', 'stack-at-start', 'any-when-ahead'])
      expect(meta({ territoryClaim }).rulesOptions).toEqual({ territoryClaim });
    expect(meta({ territoryClaim: 'other' }).rulesOptions).toBeUndefined();
    for (const recovery of ['no-placement', 'empty-hand', 'empty-hand-or-no-stack'])
      expect(meta({ recovery }).rulesOptions).toEqual({ recovery });
    expect(meta({ recovery: 'other' }).rulesOptions).toBeUndefined();
    expect(meta({ claimStacks: 'one-player' }).rulesOptions).toEqual({ claimStacks: 'one-player' });
    expect(meta({ claimStacks: 'other' }).rulesOptions).toBeUndefined();
    expect(meta({ territoryRules: 'other' }).rulesOptions).toBeUndefined();
    expect(meta({ realMoves: 'played' }).rulesOptions).toEqual({ realMoves: 'played' });
    expect(meta({ realMoves: 'other' }).rulesOptions).toBeUndefined();
    expect(meta({ leaveRing: 'either' }).rulesOptions).toEqual({ leaveRing: 'either' });
    expect(meta({ leaveRing: 'other' }).rulesOptions).toBeUndefined();
  });

  it('copies ringsPerPlayer only when an integer (lines 34-35)', () => {
    expect(meta({ ringsPerPlayer: 18 }).rulesOptions).toEqual({ ringsPerPlayer: 18 });
    expect(meta({ ringsPerPlayer: 0 }).rulesOptions).toEqual({ ringsPerPlayer: 0 });
    expect(meta({ ringsPerPlayer: 18.5 }).rulesOptions).toBeUndefined();
    expect(meta({ ringsPerPlayer: '18' }).rulesOptions).toBeUndefined();
    expect(meta({ ringsPerPlayer: undefined }).rulesOptions).toBeUndefined();
  });

  it('copies lpsRoundsRequired only when an integer (lines 36-37)', () => {
    expect(meta({ lpsRoundsRequired: 3 }).rulesOptions).toEqual({ lpsRoundsRequired: 3 });
    expect(meta({ lpsRoundsRequired: 2.5 }).rulesOptions).toBeUndefined();
    expect(meta({ lpsRoundsRequired: '3' }).rulesOptions).toBeUndefined();
  });

  it('omits rulesOptions entirely when nothing qualifies, or there is no source (line 41)', () => {
    expect(replayMetadata({ status: 'active' })).toEqual({});
    expect(meta({ unknownOnly: true })).toEqual({});
  });

  it('reads options from gameState first, falling back to finalState (line 25)', () => {
    expect(
      replayMetadata({
        status: 'active',
        gameState: { rulesOptions: { ringsPerPlayer: 10 } },
        finalState: { rulesOptions: { ringsPerPlayer: 20 } },
      }).rulesOptions
    ).toEqual({ ringsPerPlayer: 10 });
    expect(
      replayMetadata({
        status: 'active',
        gameState: {},
        finalState: { rulesOptions: { ringsPerPlayer: 20 } },
      }).rulesOptions
    ).toEqual({ ringsPerPlayer: 20 });
    // A present-but-empty gameState rulesOptions still wins over finalState (?? only skips nullish).
    expect(
      replayMetadata({
        status: 'active',
        gameState: { rulesOptions: {} },
        finalState: { rulesOptions: { ringsPerPlayer: 20 } },
      }).rulesOptions
    ).toBeUndefined();
  });

  it('does not leak other snapshot keys into the result or rulesOptions (lines 26-42)', () => {
    const out = replayMetadata({
      status: 'active',
      rngSeed: 5,
      gameState: {
        privateNotes: 'secret',
        turnObservations: [1],
        hostId: 'u1',
        rulesOptions: {
          turnProtocol: 'explicit-v2',
          departureProtocol: 'r185-v1',
          swapRuleEnabled: true,
          ringsPerPlayer: 18,
          lpsRoundsRequired: 3,
          privateObservations: ['x'],
          hostSecret: 's',
        },
      },
      finalState: { token: 'tok', rulesOptions: { ringsPerPlayer: 99 } },
    });
    expect(Object.keys(out).sort()).toEqual(['rngSeed', 'rulesOptions']);
    expect(Object.keys(out.rulesOptions!).sort()).toEqual([
      'departureProtocol',
      'lpsRoundsRequired',
      'ringsPerPlayer',
      'swapRuleEnabled',
      'turnProtocol',
    ]);
  });
});

describe('replayMetadata: seed', () => {
  it('prefers game.rngSeed, then state.rngSeed, then final.rngSeed (line 38)', () => {
    const both = { gameState: { rngSeed: 2 }, finalState: { rngSeed: 3 } };
    expect(replayMetadata({ status: 'active', rngSeed: 1, ...both }).rngSeed).toBe(1);
    expect(replayMetadata({ status: 'active', ...both }).rngSeed).toBe(2);
    expect(replayMetadata({ status: 'active', rngSeed: null, ...both }).rngSeed).toBe(2);
    expect(replayMetadata({ status: 'active', finalState: { rngSeed: 3 } }).rngSeed).toBe(3);
  });

  it('keeps a seed of 0 (?? not ||) (line 38)', () => {
    expect(
      replayMetadata({ status: 'active', rngSeed: 0, gameState: { rngSeed: 9 } }).rngSeed
    ).toBe(0);
  });

  it('omits a non-integer or non-number seed (line 40)', () => {
    expect(replayMetadata({ status: 'active', rngSeed: 1.5 })).toEqual({});
    expect(replayMetadata({ status: 'active', gameState: { rngSeed: '7' } })).toEqual({});
    expect(replayMetadata({ status: 'active', gameState: { rngSeed: NaN } })).toEqual({});
  });

  it('drops a bad game.rngSeed without falling back to a valid saved seed (line 38)', () => {
    // NOTE(owner): `??` only skips null/undefined, so a non-integer game.rngSeed hides a valid
    // state.rngSeed and the replay loses its seed. Pinned as today's behaviour.
    expect(replayMetadata({ status: 'active', rngSeed: 1.5, gameState: { rngSeed: 4 } })).toEqual(
      {}
    );
  });
});

describe('replayMetadata: result', () => {
  it('returns config only for statuses that are not finished (line 43)', () => {
    for (const status of ['active', 'waiting', 'paused', '']) {
      expect(replayMetadata({ status, rngSeed: 1, outcome: 'ring_elimination' })).toEqual({
        rngSeed: 1,
      });
    }
    for (const status of ['completed', 'abandoned', 'finished']) {
      expect(replayMetadata({ status, rngSeed: 1, outcome: 'ring_elimination' }).result).toEqual({
        reason: 'ring_elimination',
      });
    }
  });

  it('returns config only when no reason can be found (line 47)', () => {
    expect(replayMetadata({ status: 'completed', rngSeed: 1 })).toEqual({ rngSeed: 1 });
    // an unusable winner is not examined without a reason
    expect(replayMetadata({ status: 'completed', gameState: { result: { winner: 99 } } })).toEqual(
      {}
    );
  });

  it('takes reason from saved result, then outcome, then abandonment (lines 45-46)', () => {
    const g = { status: 'abandoned', outcome: 'timeout', gameState: { result: { reason: 'x' } } };
    expect(replayMetadata(g).result).toEqual({ reason: 'x' });
    expect(replayMetadata({ status: 'abandoned', outcome: 'timeout' }).result).toEqual({
      reason: 'timeout',
    });
    expect(replayMetadata({ status: 'abandoned' }).result).toEqual({ reason: 'abandonment' });
    expect(replayMetadata({ status: 'abandoned', outcome: null }).result).toEqual({
      reason: 'abandonment',
    });
    expect(replayMetadata({ status: 'completed', outcome: null })).toEqual({});
  });

  it('takes the saved result from state.result, then final.gameResult, then state.gameResult (line 44)', () => {
    const base = { status: 'completed' };
    expect(
      replayMetadata({
        ...base,
        gameState: { result: { reason: 'a' }, gameResult: { reason: 'c' } },
        finalState: { gameResult: { reason: 'b' } },
      }).result?.reason
    ).toBe('a');
    expect(
      replayMetadata({
        ...base,
        gameState: { gameResult: { reason: 'c' } },
        finalState: { gameResult: { reason: 'b' } },
      }).result?.reason
    ).toBe('b');
    expect(
      replayMetadata({ ...base, gameState: { gameResult: { reason: 'c' } } }).result?.reason
    ).toBe('c');
  });

  it('takes winner from the saved result, else finalState.winner (line 48)', () => {
    const base = { status: 'completed', outcome: 'r' };
    expect(
      replayMetadata({
        ...base,
        gameState: { result: { reason: 'r', winner: 2 } },
        finalState: { winner: 3 },
      }).result
    ).toEqual({ reason: 'r', winner: 2 });
    expect(
      replayMetadata({ ...base, gameState: { result: { reason: 'r' } }, finalState: { winner: 3 } })
        .result
    ).toEqual({ reason: 'r', winner: 3 });
    // An explicit saved null wins over finalState and is kept as null.
    expect(
      replayMetadata({
        ...base,
        gameState: { result: { reason: 'r', winner: null } },
        finalState: { winner: 3 },
      }).result
    ).toEqual({ reason: 'r', winner: null });
    // No winner anywhere: no winner key.
    expect(Object.keys(replayMetadata(base).result!)).toEqual(['reason']);
  });

  it('does not copy other saved-result fields (line 70)', () => {
    const out = replayMetadata({
      status: 'completed',
      gameState: { result: { reason: 'r', winner: 1, secret: 'x', moves: [1] } },
    });
    expect(Object.keys(out.result!).sort()).toEqual(['reason', 'winner']);
  });

  describe('winner seat check (lines 49-57)', () => {
    const withWinner = (winner: unknown, maxPlayers?: number) =>
      replayMetadata({
        status: 'completed',
        outcome: 'r',
        maxPlayers,
        gameState: { result: { winner } },
      });

    it.each([0, -1, 5, 1.5, '1', NaN, true, {}])('refuses winner %p', (w) => {
      expect(() => withWinner(w)).toThrow('Invalid saved winner seat');
    });

    it('accepts the nearest valid seats and null', () => {
      expect(withWinner(1).result?.winner).toBe(1);
      expect(withWinner(4).result?.winner).toBe(4);
      expect(withWinner(null).result?.winner).toBeNull();
    });

    it('bounds the seat by maxPlayers (default 4)', () => {
      expect(() => withWinner(3, 2)).toThrow('Invalid saved winner seat');
      expect(withWinner(2, 2).result?.winner).toBe(2);
      expect(withWinner(3, 3).result?.winner).toBe(3);
    });

    it('also checks finalState.winner when the saved result has none', () => {
      expect(() =>
        replayMetadata({
          status: 'completed',
          outcome: 'r',
          gameState: {},
          finalState: { winner: 9 },
        })
      ).toThrow('Invalid saved winner seat');
    });
  });

  describe('final score (lines 61-66)', () => {
    const s1 = score(2, 1);
    const s2 = score(2, 2);
    const game = (extra: Record<string, unknown>, saved: Record<string, unknown> = {}) => ({
      status: 'completed',
      outcome: 'r',
      maxPlayers: 2,
      gameState: { result: { reason: 'r', ...saved } },
      ...extra,
    });

    it('is not read unless finalScore is a key of game and maxPlayers is defined (line 61)', () => {
      expect(
        replayMetadata({
          status: 'completed',
          outcome: 'r',
          maxPlayers: 2,
          gameState: { result: { reason: 'r', finalScore: s1 } },
        }).result
      ).toEqual({ reason: 'r' });
      expect(replayMetadata({ status: 'completed', outcome: 'r', finalScore: s1 }).result).toEqual({
        reason: 'r',
      });
    });

    it('throws when the stored and the in-result scores disagree (line 65)', () => {
      expect(() => replayMetadata(game({ finalScore: s1 }, { finalScore: s2 }))).toThrow(
        'Saved score disagrees with result'
      );
    });

    it('accepts equal scores (also as JSON-shaped copies) and returns the stored one (lines 64-66)', () => {
      const out = replayMetadata(
        game({ finalScore: s1 }, { finalScore: JSON.parse(JSON.stringify(s1)) })
      );
      expect(out.result?.finalScore).toEqual(s1);
    });

    it('uses whichever copy exists when only one does (line 66)', () => {
      expect(replayMetadata(game({ finalScore: s1 })).result?.finalScore).toEqual(s1);
      expect(
        replayMetadata(game({ finalScore: null }, { finalScore: s2 })).result?.finalScore
      ).toEqual(s2);
      expect(replayMetadata(game({ finalScore: null })).result).toEqual({ reason: 'r' });
    });

    it('treats empty historical score maps as unknown, not as a disagreement (readFinalScore)', () => {
      const empty = { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} };
      expect(
        replayMetadata(game({ finalScore: empty }, { finalScore: s1 })).result?.finalScore
      ).toEqual(s1);
    });

    it('lets a malformed stored score escape from readFinalScore (line 62)', () => {
      expect(() => replayMetadata(game({ finalScore: [1] }))).toThrow('Invalid replay score.');
      expect(() => replayMetadata(game({ finalScore: score(3) }))).toThrow('Invalid replay score.');
    });

    it('keeps only the three public counters in the projected score', () => {
      const out = replayMetadata(game({ finalScore: { ...s1, extra: { 1: 1 } } }));
      expect(Object.keys(out.result!.finalScore!).sort()).toEqual([
        'ringsEliminated',
        'ringsRemaining',
        'territorySpaces',
      ]);
    });
  });

  it('propagates malformed snapshots (lines 23-24)', () => {
    expect(() => replayMetadata({ status: 'active', gameState: '[]' })).toThrow(
      'Invalid saved game snapshot'
    );
    expect(() => replayMetadata({ status: 'active', finalState: 3 })).toThrow(
      'Invalid saved game snapshot'
    );
  });
});

describe('replayOpponents', () => {
  const game = { id: 'g', maxPlayers: 3 };
  const run = (aiOpponents: unknown, extra: Record<string, unknown> = {}, total = 10) =>
    replayOpponents({ ...game, gameState: { aiOpponents, ...extra } }, total);

  it('returns [] with no opponents (line 88)', () => {
    expect(replayOpponents({ ...game, gameState: null }, 5)).toEqual([]);
    expect(run(undefined)).toEqual([]);
    expect(run({ count: 0 })).toEqual([]);
    expect(run({})).toEqual([]);
  });

  it('numbers AI seats from the end and builds service players (lines 99-135)', () => {
    expect(run({ count: 2, difficulty: [3], aiTypes: ['minimax'], aiType: 'fallback' })).toEqual([
      {
        playerNumber: 2,
        playerType: 'ai',
        username: 'AI (Level 3)',
        aiMode: 'service',
        aiDifficulty: 3,
        aiType: 'minimax',
      },
      {
        // seat 3: no difficulty entry, falls back to aiType
        playerNumber: 3,
        playerType: 'ai',
        username: 'AI Player 3',
        aiMode: 'service',
        aiType: 'fallback',
      },
    ]);
  });

  it('omits aiType when it is not a string and difficulty when null (lines 132-134)', () => {
    const [p] = run({ count: 1, difficulty: [null], aiTypes: [5] });
    expect(p).toEqual({
      playerNumber: 3,
      playerType: 'ai',
      username: 'AI Player 3',
      aiMode: 'service',
    });
  });

  it('shows a local heuristic seat with no changes as "Local AI (weaker)" (lines 105-125)', () => {
    expect(run({ count: 1, mode: 'local_heuristic', difficulty: [4] })).toEqual([
      {
        playerNumber: 3,
        playerType: 'ai',
        username: 'Local AI (weaker)',
        aiMode: 'local_heuristic',
        requestedDifficulty: 4,
        localAfterMove: 0,
      },
    ]);
  });

  it('treats a seat listed in _localOpponents with no change as local without localAfterMove (lines 105-127)', () => {
    expect(run({ count: 1 }, { _localOpponents: ['ai-g-3'] })).toEqual([
      {
        playerNumber: 3,
        playerType: 'ai',
        username: 'Local AI (weaker)',
        aiMode: 'local_heuristic',
      },
    ]);
  });

  it('names a seat that switched to local after a move (lines 104-123)', () => {
    const [p] = run(
      { count: 1, difficulty: [2] },
      {
        _localOpponents: ['ai-g-3'],
        _opponentChanges: [{ playerId: 'ai-g-3', afterMove: 4 }],
      }
    );
    expect(p).toEqual({
      playerNumber: 3,
      playerType: 'ai',
      username: 'Local AI (after move 4)',
      aiMode: 'local_heuristic',
      requestedDifficulty: 2,
      localAfterMove: 4,
    });
  });

  it('accepts a switch after move 0 and after the last move (lines 112-113)', () => {
    const at = (afterMove: number) =>
      run(
        { count: 1 },
        { _localOpponents: ['ai-g-3'], _opponentChanges: [{ playerId: 'ai-g-3', afterMove }] },
        10
      )[0];
    expect(at(0).username).toBe('Local AI (weaker)');
    expect(at(0).localAfterMove).toBe(0);
    expect(at(10).localAfterMove).toBe(10);
  });

  it('ignores local_heuristic mode afterMove value in the change record (line 106)', () => {
    const [p] = run(
      { count: 1, mode: 'local_heuristic' },
      { _localOpponents: ['ai-g-3'], _opponentChanges: [{ playerId: 'ai-g-3', afterMove: 5 }] }
    );
    expect(p.localAfterMove).toBe(0);
    expect(p.username).toBe('Local AI (weaker)');
  });

  it('does not leak private fields (offer, host id, errors) into players', () => {
    const [p] = run(
      { count: 1, hostId: 'h', offer: 'o' },
      {
        _localOpponents: ['ai-g-3'],
        _opponentChanges: [{ playerId: 'ai-g-3', afterMove: 1, error: 'boom', hostId: 'h' }],
      }
    );
    expect(Object.keys(p).sort()).toEqual([
      'aiMode',
      'localAfterMove',
      'playerNumber',
      'playerType',
      'username',
    ]);
  });

  describe('Invalid saved opponent count (lines 89-90)', () => {
    it.each([[-1], [1.5], [4], ['2'], [true]])('refuses count %p', (count) => {
      expect(() => run({ count })).toThrow('Invalid saved opponent count');
    });
    it('accepts count equal to maxPlayers', () => {
      expect(run({ count: 3 })).toHaveLength(3);
      expect(run({ count: 3 })[0].playerNumber).toBe(1);
    });
  });

  describe('Invalid saved opponent metadata (lines 93-97)', () => {
    it('refuses non-array _localOpponents or _opponentChanges', () => {
      expect(() => run({ count: 1 }, { _localOpponents: 'ai-g-3' })).toThrow(
        'Invalid saved opponent metadata'
      );
      expect(() => run({ count: 1 }, { _opponentChanges: {} })).toThrow(
        'Invalid saved opponent metadata'
      );
      expect(run({ count: 1 }, { _localOpponents: [], _opponentChanges: [] })).toHaveLength(1);
    });
    it('is not checked when there are no opponents (line 88)', () => {
      expect(run({ count: 0 }, { _localOpponents: 'x' })).toEqual([]);
    });
  });

  describe('Invalid saved opponent transition (lines 107-115)', () => {
    const change = (afterMove: unknown, extra: Record<string, unknown> = {}) =>
      run(
        { count: 1, ...extra },
        {
          _localOpponents: ['ai-g-3'],
          _opponentChanges: [{ playerId: 'ai-g-3', afterMove }],
        },
        10
      );

    it.each([[-1], [11], [1.5], ['3'], [undefined], [NaN], [Number.MAX_SAFE_INTEGER + 1]])(
      'refuses afterMove %p',
      (afterMove) => {
        expect(() => change(afterMove)).toThrow('Invalid saved opponent transition');
      }
    );

    it('refuses two changes for one seat', () => {
      const c = { playerId: 'ai-g-3', afterMove: 1 };
      expect(() =>
        run({ count: 1 }, { _localOpponents: ['ai-g-3'], _opponentChanges: [c, c] })
      ).toThrow('Invalid saved opponent transition');
    });

    it('refuses a change for a seat that is not local', () => {
      expect(() =>
        run({ count: 1 }, { _opponentChanges: [{ playerId: 'ai-g-3', afterMove: 1 }] })
      ).toThrow('Invalid saved opponent transition');
    });

    it('accepts the nearest valid change', () => {
      expect(change(3)[0].localAfterMove).toBe(3);
    });
  });

  describe('Unknown saved local opponent (lines 138-142)', () => {
    it('refuses a local id that matches no projected seat', () => {
      expect(() => run({ count: 1 }, { _localOpponents: ['ai-g-2'] })).toThrow(
        'Unknown saved local opponent'
      );
      expect(() => run({ count: 1 }, { _localOpponents: ['ai-other-3'] })).toThrow(
        'Unknown saved local opponent'
      );
    });
    it('refuses a change whose seat is not in _localOpponents', () => {
      expect(() =>
        run(
          { count: 1, mode: 'local_heuristic' },
          { _opponentChanges: [{ playerId: 'ai-g-3', afterMove: 0 }] }
        )
      ).toThrow('Unknown saved local opponent');
    });
    it('refuses a null change entry', () => {
      expect(() => run({ count: 1 }, { _opponentChanges: [null] })).toThrow(
        'Unknown saved local opponent'
      );
    });
    it('accepts a local id that matches a projected seat', () => {
      expect(run({ count: 1 }, { _localOpponents: ['ai-g-3'] })).toHaveLength(1);
    });
  });

  it('propagates malformed gameState (line 83)', () => {
    expect(() => replayOpponents({ ...game, gameState: '[]' }, 1)).toThrow(
      'Invalid saved game snapshot'
    );
  });
});

describe('purity', () => {
  it('does not mutate its inputs', () => {
    const snapshot = {
      rngSeed: 3,
      rulesOptions: {
        turnProtocol: 'explicit-v2',
        departureProtocol: 'r185-v1',
        ringsPerPlayer: 9,
      },
      result: { reason: 'r', winner: 2, finalScore: score(2, 1) },
      aiOpponents: { count: 1, difficulty: [2], aiTypes: ['x'] },
      _localOpponents: ['ai-g-2'],
      _opponentChanges: [{ playerId: 'ai-g-2', afterMove: 1 }],
    };
    const meta = {
      status: 'completed',
      maxPlayers: 2,
      finalScore: score(2, 1),
      gameState: snapshot,
      finalState: { winner: 1 },
    };
    const before = structuredClone(meta);
    deepFreeze(meta); // strict-mode writes to frozen objects would throw
    const out = replayMetadata(meta);
    replayOpponents({ id: 'g', maxPlayers: 2, gameState: meta.gameState }, 5);
    expect(meta).toEqual(before);
    // returned data is detached from frozen inputs where it matters: a copy of the rules options
    expect(out.rulesOptions).not.toBe(snapshot.rulesOptions);
  });

  it('does not mutate a JSON-string snapshot input', () => {
    const text = JSON.stringify({ rulesOptions: { ringsPerPlayer: 4 } });
    const copy = String(text);
    replayMetadata({ status: 'active', gameState: text });
    expect(text).toBe(copy);
  });
});

it.each([
  [2, {}],
  [2, { claim: 'last-stack' }],
  [2, { classic: true }],
  [3, {}],
] as const)('keeps the rules of a new game for %i players with %j', (maxPlayers, choice) => {
  const rulesOptions = rulesForNewGame('square8', maxPlayers, choice);
  const saved = replayMetadata({ status: 'active', maxPlayers, gameState: { rulesOptions } });
  expect(saved.rulesOptions).toEqual(rulesOptions);
});
