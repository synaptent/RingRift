import { readStoredMove } from '../../src/shared/replay/storedMove';
/**
 * The game-history and replay panels rebuild positions with
 * reconstructStateAtMove from MoveRecords. Replays of real games broke after
 * the first turn (processTurn does not append to moveHistory, so the turn
 * looked empty and the player was sent to forced elimination), and records
 * dropped the elimination context and recovery fields, so line rewards took
 * a whole cap and recovery moves failed.
 *
 * Replays the Python differential fixture (all boards, 2-4 players) through
 * MoveRecords and checks the board and ring counts against Python's.
 */
import { digest } from '../utils/pythonBoardDigest';
import {
  reconstructStateAtMove,
  reconstructStateAtMoveWithOptions,
} from '../../src/shared/engine/replayHelpers';
import type { GameState } from '../../src/shared/types/game';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { deadPlacementGame, games, toRecord } from '../utils/differentialRecords';

describe('reconstructStateAtMove replays recorded games', () => {
  it.each(games.map((g) => [`${g.board} ${g.players}p seed ${g.seed}`, g] as const))(
    '%s',
    (_name, game) => {
      const record = toRecord(game);
      const n = game.moves.length;
      const checkpoints = [...new Set([n, 1, n >> 1, n - 1, 4].filter((k) => k > 0))];
      // One pass: onBeforeMove(state, i) sees the position after i moves, so it
      // gives every checkpoint k < n. The final state (k = n) is the return
      // value, which also runs the end-of-record checks. Options match the
      // public reconstructStateAtMove. Snapshot at capture time.
      const snapshot = (state: GameState) => ({
        length: state.moveHistory.length,
        tuple: [
          state.currentPlayer,
          state.currentPhase,
          state.gameStatus,
          state.winner ?? null,
          digest(state),
        ],
      });
      const wanted = new Set(checkpoints.filter((k) => k < n));
      const captured = new Map<number, ReturnType<typeof snapshot>>();
      const final = reconstructStateAtMoveWithOptions(record, n, {
        skipAutoLineProcessing: true,
        skipSingleTerritoryAutoProcess: true,
        onBeforeMove: (state, i) => {
          if (wanted.has(i)) captured.set(i, snapshot(state));
        },
      });
      captured.set(n, snapshot(final));
      for (const k of checkpoints) {
        const got = captured.get(k)!;
        expect(got.length).toBe(k);
        expect(got.tuple).toEqual(game.states[k - 1]);
      }
    },
    120_000
  );
});

describe('Canonical replay boundaries', () => {
  it('preserves the initial settings and keeps an unfinished prefix active', () => {
    const record = toRecord(games[0]);
    record.rulesOptions = { ringsPerPlayer: 12, lpsRoundsRequired: 2, swapRuleEnabled: true };
    record.moves = record.moves.slice(0, 4);
    record.totalMoves = record.moves.length;
    const initial = reconstructStateAtMove(record, 0);
    expect(initial.players[0].ringsInHand).toBe(12);
    expect(initial.rngSeed).toBe(record.rngSeed);
    expect(initial.rulesOptions).toEqual(record.rulesOptions);
    const after = reconstructStateAtMove(record, 4);
    expect(after.gameStatus).toBe('active');
    expect(after.winner).toBeUndefined();
    expect(after.currentPlayer).toBe(2);
    expect(after.moveHistory.map((m) => m.moveNumber)).toEqual([1, 2, 3, 4]);
    expect(reconstructStateAtMove(record, 1).moveHistory).toHaveLength(1);
    expect(digest(reconstructStateAtMove(record, 4))).toBe(digest(after));
  });

  it.each([{ moveNumber: 1 }, { moveNumber: 3 }, { player: 2 }, { type: 'no_territory_action' }])(
    'reports the first broken step %j',
    (mutation) => {
      const record = toRecord(games[0]);
      Object.assign(record.moves[1], mutation);
      expect(() => reconstructStateAtMove(record, 2)).toThrow(/move 2\b/i);
      expect(reconstructStateAtMove(record, 1).moveHistory).toHaveLength(1);
    }
  );
});

it.each(['resignation', 'timeout', 'abandonment'] as const)(
  'applies an external %s only at the end',
  (outcome) => {
    const record = toRecord(games[0]);
    record.moves = record.moves.slice(0, 2);
    record.totalMoves = 2;
    record.outcome = outcome;
    if (outcome !== 'abandonment') record.winner = 2;
    else delete record.winner;
    expect(reconstructStateAtMove(record, 1).gameStatus).toBe('active');
    const last = reconstructStateAtMove(record, 2);
    expect(last.currentPhase).toBe('game_over');
    expect(last.winner).toBe(record.winner);
    expect(last.gameStatus).toBe(outcome === 'abandonment' ? 'abandoned' : 'completed');
    record.metadata.tags.push('result_unavailable');
    expect(reconstructStateAtMove(record, 2).gameStatus).toBe('active');
  }
);

it('round trips the recorded decisions for all twelve games through the wire reader', () => {
  for (const game of games) {
    const record = toRecord(game);
    const projection = game.moves.map((move, i) =>
      readStoredMove(
        {
          moveNumber: i + 1,
          moveType: String(move.type),
          moveData: move,
        },
        i + 1,
        game.players
      )
    );
    expect(projection).toEqual(record.moves);
  }
});

it('rejects a relabeled finish or fabricated score only at the completed boundary', () => {
  const record = toRecord(games.find((g) => g.board === 'hex8' && g.players === 2)!);
  record.metadata.tags = ['backend_history'];
  const last = reconstructStateAtMove(record, record.totalMoves);
  expect(last.gameStatus).toBe('completed');
  const forged = { ...record, outcome: 'resignation' as const };
  expect(reconstructStateAtMove(forged, record.totalMoves - 1).gameStatus).toBe('active');
  expect(() => reconstructStateAtMove(forged, record.totalMoves)).toThrow(/reason|outcome/i);
  expect(() =>
    reconstructStateAtMove(
      { ...record, finalScore: { ...record.finalScore, ringsRemaining: { 1: 3, 2: 5 } } },
      record.totalMoves
    )
  ).toThrow(/score/i);
});

it('tracks a later local substitute through an earlier seat swap', () => {
  const record = toRecord(games.find((g) => g.board === 'square8' && g.players === 2)!);
  record.rulesOptions = { swapRuleEnabled: true };
  record.players = [
    { id: 'owner', username: 'Host', playerNumber: 1, playerType: 'human' },
    {
      id: 'opponent',
      playerNumber: 2,
      playerType: 'ai',
      username: 'Local AI (after move 5)',
      aiMode: 'local_heuristic',
      requestedDifficulty: 8,
      localAfterMove: 5,
    },
  ];
  record.moves = record.moves.slice(0, 4);
  record.moves.push({
    type: 'swap_sides',
    player: 2,
    moveNumber: 5,
    to: { x: 0, y: 0 },
    thinkTimeMs: 0,
  });
  record.totalMoves = 5;
  record.metadata.tags = ['result_unavailable'];
  const before = reconstructStateAtMove(record, 4);
  expect(before.players[1].username).toMatch(/Level 8/);
  expect(before.players[1].username).not.toMatch(/Local/);
  const changed = reconstructStateAtMove(record, 5);
  expect(changed.players[0]).toMatchObject({ id: 'opponent', username: 'Local AI (weaker)' });
  expect(changed.players[1].id).toBe('owner');
});

it('rejects the historical two-ring dead placement at 825, preserving the 824 legal actions', () => {
  const record = toRecord(deadPlacementGame);
  const target = { x: 7, y: -6, z: -1 };
  expect(record.moves[824]).toMatchObject({
    type: 'place_ring',
    player: 1,
    placementCount: 2,
    to: target,
  });
  const before = reconstructStateAtMove(record, 824);
  expect(digest(before)).toBe(deadPlacementGame.states[823][4]);
  expect(
    getValidMoves(before)
      .filter(
        (m) =>
          m.type === 'place_ring' &&
          m.to.x === target.x &&
          m.to.y === target.y &&
          m.to.z === target.z
      )
      .map((m) => m.placementCount)
  ).toEqual([1, 3]);
  expect(() => reconstructStateAtMove(record, 825)).toThrow(/825.*placement.*no legal moves/i);
}, 120_000);
