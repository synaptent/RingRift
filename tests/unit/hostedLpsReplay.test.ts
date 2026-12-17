import type { GameRecord } from '../../src/shared/types/gameRecord';
import type { Move } from '../../src/shared/types/game';
import {
  reconstructStateAtMove,
  reconstructStateAtMoveWithOptions,
} from '../../src/shared/engine/replayHelpers';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import { scorePosition } from '../../src/shared/engine/finalScore';
import { fingerprintGameState } from '../../src/shared/engine/core';
import hosted from '../fixtures/hosted-recovery-712.json';
import archived from '../fixtures/hosted-lps-712.json';

// Synthetic PG round trip from scripts/verify-hosted-replay.ts. The Python
// regression independently plays the same actions without a stored winner.
const record = hosted as unknown as GameRecord;

describe('hosted square8 multisegment game with a swap and recovery slides', () => {
  it('opens the same active position as the first recorded decision', () => {
    const initial = reconstructStateAtMove(record, 0);
    let inspected = false;
    reconstructStateAtMoveWithOptions(record, 1, {
      onBeforeMove(state, applied) {
        expect(applied).toBe(0);
        expect(initial.gameStatus).toBe(state.gameStatus);
        expect(fingerprintGameState(initial)).toEqual(fingerprintGameState(state));
        inspected = true;
      },
    });
    expect(inspected).toBe(true);
    expect(initial).toMatchObject({
      gameStatus: 'active',
      currentPlayer: 1,
      currentPhase: 'ring_placement',
      moveHistory: [],
    });
  });

  it('changes only the two recovery decision types in the new host run', () => {
    expect(record.moves).toEqual(
      archived.moves.map((m) =>
        [139, 147].includes(m.moveNumber) ? { ...m, type: 'skip_territory_processing' } : m
      )
    );
    for (const moveNumber of [139, 147]) {
      const invalid = {
        ...record,
        moves: record.moves.map((m) =>
          m.moveNumber === moveNumber ? { ...m, type: 'no_territory_action' as const } : m
        ),
      };
      expect(() => reconstructStateAtMove(invalid, moveNumber)).toThrow(
        new RegExp('move ' + moveNumber + '.*territory')
      );
    }
  });

  it('reaches the recorded LPS ending only on the final action', () => {
    const before = reconstructStateAtMove(record, 163);
    expect(before.gameStatus).toBe('active');
    const final = reconstructStateAtMove(record, 164);
    expect(final).toMatchObject({ gameStatus: 'completed', winner: 1, currentPhase: 'game_over' });
    expect(scorePosition(final)).toEqual(record.finalScore);
    expect(final.moveHistory).toHaveLength(164);
    expect(() => reconstructStateAtMove({ ...record, winner: 2 }, 164)).toThrow(/winner/);
    expect(() => reconstructStateAtMove({ ...record, outcome: 'ring_elimination' }, 164)).toThrow(
      /reason/
    );
    expect(() =>
      reconstructStateAtMove(
        { ...record, rulesOptions: { ...record.rulesOptions, lpsRoundsRequired: 5 } },
        164
      )
    ).toThrow(/still active/);
  });
  it('agrees at the last turn boundary in strict adapter replay without a declared result', async () => {
    const initialState = { ...reconstructStateAtMove(record, 0), gameStatus: 'active' as const };
    const engine = new CanonicalReplayEngine({
      gameId: record.id,
      boardType: record.boardType,
      numPlayers: 2,
      initialState,
      strictReplay: true,
    });
    let last;
    for (const m of record.moves) {
      expect(engine.isGameOver()).toBe(false);
      last = await engine.applyMove({
        ...m,
        id: String(m.moveNumber),
        timestamp: new Date(0),
        thinkTime: 0,
      } as Move);
      expect(last.error).toBeUndefined();
    }
    expect(last?.victoryResult).toEqual({
      winner: 1,
      reason: 'last_player_standing',
      finalScore: record.finalScore,
    });
    expect(engine.getVictoryResult()).toEqual(last?.victoryResult);
    expect(fingerprintGameState(engine.getState())).toEqual(
      fingerprintGameState(reconstructStateAtMove(record, 164))
    );
    const extra = await engine.applyMove({
      ...record.moves[0],
      moveNumber: 165,
      id: 'extra',
      timestamp: new Date(0),
      thinkTime: 0,
    } as Move);
    expect(extra.success).toBe(false);
    expect(engine.getMoveCount()).toBe(164);
  });
});
