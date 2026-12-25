/**
 * RED -> GREEN parity & robustness tests for Wave 25 TS shared engine modules:
 * - src/shared/engine/recordedDeparture.ts
 * - src/shared/engine/departureWinner.ts
 * - src/shared/engine/finalScore.ts
 * - src/shared/engine/turnStartLps.ts
 * - src/shared/engine/rulesConfig.ts
 */

import { applyRecordedDeparture } from '../../src/shared/engine/recordedDeparture';
import { winnerAfterDeparture } from '../../src/shared/engine/departureWinner';
import {
  matchesFinalScore,
  readFinalScore,
  scorePosition,
} from '../../src/shared/engine/finalScore';
import { trackTurnStartLps } from '../../src/shared/engine/turnStartLps';
import {
  getEffectiveLineLengthThreshold,
  getEffectiveRingsPerPlayer,
} from '../../src/shared/engine/rulesConfig';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import { createLpsTrackingState } from '../../src/shared/engine/lpsTracking';
import type { BoardType, GameState, Move, Player, TimeControl } from '../../src/shared/types/game';

function make3pPlayers(): Player[] {
  return [1, 2, 3].map((n) => ({
    id: `p${n}`,
    username: `P${n}`,
    type: 'human',
    playerNumber: n,
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
}

const timeControl: TimeControl = {
  initialTime: 600,
  increment: 0,
  type: 'rapid',
};

describe('Wave 25: recordedDeparture, departureWinner, finalScore, turnStartLps, rulesConfig', () => {
  describe('recordedDeparture', () => {
    it('clears stale formedLines and territories when current player departs mid-turn in 3p/4p', () => {
      const state = createInitialGameState(
        'dep-stale',
        'square8',
        make3pPlayers(),
        timeControl,
        true,
        1,
        { turnProtocol: 'explicit-v2', departureProtocol: 'r185-v1' }
      );
      state.gameStatus = 'active';
      state.currentPlayer = 1;
      state.currentPhase = 'line_processing';
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
          ],
          length: 3,
          direction: { x: 1, y: 0 },
        },
      ];
      state.board.territories.set('t1', {
        spaces: [{ x: 0, y: 1 }],
        controllingPlayer: 1,
        isDisconnected: true,
      });

      const resignMove: Move = {
        id: 'dep-1',
        type: 'resign',
        player: 1,
        to: { x: 0, y: 0 },
        timestamp: new Date(1000),
        thinkTime: 0,
        moveNumber: 1,
      };
      const next = applyRecordedDeparture(state, resignMove);

      expect(next.currentPlayer).toBe(2);
      expect(next.currentPhase).toBe('ring_placement');
      expect(next.board.formedLines).toEqual([]);
      expect(next.board.territories.size).toBe(0);
      // Original state must remain untouched
      expect(state.board.formedLines).toHaveLength(1);
      expect(state.board.territories.size).toBe(1);
    });
  });

  describe('departureWinner', () => {
    it('skips already-departed R185 seats instead of awarding them victory', () => {
      const state = createInitialGameState(
        'dep-win-3p',
        'square8',
        make3pPlayers(),
        timeControl,
        true,
        2,
        { turnProtocol: 'explicit-v2', departureProtocol: 'r185-v1' }
      );
      state.gameStatus = 'active';
      // Seat 1 already resigned earlier in the 3-player game
      state.moveHistory = [
        {
          id: 'r1',
          type: 'resign',
          player: 1,
          to: { x: 0, y: 0 },
          timestamp: new Date(1000),
          thinkTime: 0,
          moveNumber: 1,
        },
      ];

      // Now seat 2 departs: surviving seat 3 must win, NOT already-departed seat 1!
      expect(winnerAfterDeparture(state, 2)).toBe(3);
    });
  });

  describe('finalScore', () => {
    it('rejects prototype-inherited seat keys and unsafe integers in matchesFinalScore and readFinalScore', () => {
      const state = createInitialGameState(
        'score-proto',
        'square8',
        make3pPlayers().slice(0, 2),
        timeControl
      );
      const expected = scorePosition(state);

      // Inherited seat keys '1'/'2' with bogus own keys '99'/'100' match Object.keys().length === 2
      const spoofed = {
        ringsEliminated: Object.assign(Object.create({ '1': 0, '2': 0 }), { '99': 0, '100': 0 }),
        territorySpaces: Object.assign(Object.create({ '1': 0, '2': 0 }), { '99': 0, '100': 0 }),
        ringsRemaining: Object.assign(Object.create({ '1': 18, '2': 18 }), { '99': 0, '100': 0 }),
      };

      expect(matchesFinalScore(spoofed, expected)).toBe(false);
      expect(() => readFinalScore(spoofed, 2)).toThrow('Invalid replay score.');

      // Unsafe integer (> Number.MAX_SAFE_INTEGER) must be rejected by matchesFinalScore too
      const unsafeScore = {
        ringsEliminated: { 1: 1e25, 2: 0 },
        territorySpaces: { 1: 0, 2: 0 },
        ringsRemaining: { 1: 0, 2: 0 },
      };
      expect(matchesFinalScore(unsafeScore, unsafeScore)).toBe(false);
    });
  });

  describe('turnStartLps', () => {
    it('memoizes hasRealAction per player within a single trackTurnStartLps call', () => {
      const state = createInitialGameState(
        'lps-memo',
        'square8',
        make3pPlayers().slice(0, 2),
        timeControl
      );
      state.gameStatus = 'active';
      state.currentPlayer = 1;
      state.currentPhase = 'ring_placement';
      state.lpsRoundsRequired = 1;

      const lps = createLpsTrackingState();
      // This turn completes a round exclusive to player 1, so evaluateLpsVictory checks player 1
      lps.counts.set(1, {
        turns: new Map([
          [1, true],
          [2, false],
        ]),
        rounds: 0,
        player: null,
        spent: false,
      });

      let p1Calls = 0;
      const hasRealAction = (pn: number) => {
        if (pn === 1) p1Calls += 1;
        return pn === 1;
      };

      const winner = trackTurnStartLps(state as GameState, lps, hasRealAction);
      expect(winner).toBe(1);
      // Must evaluate player 1 at most once instead of redundantly recomputing in update + evaluate
      expect(p1Calls).toBe(1);
    });
  });

  describe('rulesConfig', () => {
    it('throws diagnostic errors for unknown boardType and invalid ringsPerPlayer overrides', () => {
      expect(() => getEffectiveLineLengthThreshold('unknown_board' as BoardType, 2)).toThrow(
        /Unknown boardType/
      );
      expect(() => getEffectiveRingsPerPlayer('unknown_board' as BoardType)).toThrow(
        /Unknown boardType/
      );

      expect(() => getEffectiveRingsPerPlayer('square8', { ringsPerPlayer: 0 })).toThrow(
        /ringsPerPlayer/
      );
      expect(() => getEffectiveRingsPerPlayer('square8', { ringsPerPlayer: -4 })).toThrow(
        /ringsPerPlayer/
      );
      expect(() => getEffectiveRingsPerPlayer('square8', { ringsPerPlayer: Number.NaN })).toThrow(
        /ringsPerPlayer/
      );
      expect(() => getEffectiveRingsPerPlayer('square8', { ringsPerPlayer: 3.5 })).toThrow(
        /ringsPerPlayer/
      );
    });
  });
});
