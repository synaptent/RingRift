/**
 * RED -> GREEN parity & robustness tests for Wave 24 TS shared engine modules:
 * - src/shared/engine/moveActionAdapter.ts
 * - src/shared/engine/completedTurns.ts
 * - src/shared/engine/initialState.ts
 * - src/shared/engine/historyHelpers.ts
 * - src/shared/engine/weirdStateReasons.ts
 */

import {
  moveToGameAction,
  gameActionToMove,
  MoveMappingError,
} from '../../src/shared/engine/moveActionAdapter';
import { completedRoundWinner, recordExplicitAction } from '../../src/shared/engine/completedTurns';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import {
  createHistoryEntry,
  appendHistoryEntryToState,
} from '../../src/shared/engine/historyHelpers';
import {
  isSurfaceableWeirdStateReason,
  type RulesWeirdStateReasonCode,
} from '../../src/shared/engine/weirdStateReasons';
import type {
  GameState,
  Move,
  Player,
  RulesOptions,
  TimeControl,
  TurnEvidence,
} from '../../src/shared/types/game';
import type { GameState as EngineGameState } from '../../src/shared/engine/types';

function makePlayers(): Player[] {
  return [
    {
      id: 'p1',
      username: 'P1',
      type: 'human',
      playerNumber: 1,
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'p2',
      username: 'P2',
      type: 'human',
      playerNumber: 2,
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];
}

const baseTimeControl: TimeControl = {
  initialTime: 600,
  increment: 0,
  type: 'rapid',
};

describe('Wave 24: initialState, historyHelpers, moveActionAdapter, weirdStateReasons, completedTurns', () => {
  describe('moveActionAdapter', () => {
    it('resolves reversed line positions and 2D/3D hex line/territory/stack coordinates', () => {
      const hexState = createInitialGameState(
        'hex-adapter',
        'hex8',
        makePlayers(),
        baseTimeControl
      ) as unknown as EngineGameState;

      // Board uses canonical 3D hex coordinates; Move/Action supplies 2D {x,y} or reversed line order.
      (hexState.board.formedLines as unknown as Array<unknown>).push({
        player: 1,
        positions: [
          { x: 0, y: 0, z: 0 },
          { x: 1, y: 0, z: -1 },
          { x: 2, y: 0, z: -2 },
          { x: 3, y: 0, z: -3 },
        ],
        length: 4,
        direction: { x: 1, y: 0, z: -1 },
      });

      const reversed2DLineMove: Move = {
        id: 'l1',
        type: 'process_line',
        player: 1,
        to: { x: 3, y: 0 },
        formedLines: [
          {
            player: 1,
            positions: [
              { x: 3, y: 0 },
              { x: 2, y: 0 },
              { x: 1, y: 0 },
              { x: 0, y: 0 },
            ],
            length: 4,
            direction: { x: -1, y: 0 },
          },
        ],
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 1,
      };
      const lineAction = moveToGameAction(reversed2DLineMove, hexState);
      expect(lineAction).toEqual({ type: 'PROCESS_LINE', playerId: 1, lineIndex: 0 });

      // Territory region matching across 2D vs 3D hex coordinates
      (hexState.board.territories as Map<string, unknown>).set('reg-1', {
        spaces: [
          { x: 0, y: 1, z: -1 },
          { x: 1, y: 1, z: -2 },
        ],
        controllingPlayer: 1,
        isDisconnected: true,
      });
      const terrMove: Move = {
        id: 't1',
        type: 'choose_territory_option',
        player: 1,
        to: { x: 0, y: 1 },
        disconnectedRegions: [
          {
            spaces: [
              { x: 1, y: 1 },
              { x: 0, y: 1 },
            ],
            controllingPlayer: 1,
            isDisconnected: true,
          },
        ],
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 2,
      };
      const terrAction = moveToGameAction(terrMove, hexState);
      expect(terrAction).toEqual({
        type: 'PROCESS_TERRITORY',
        playerId: 1,
        regionId: 'reg-1',
      });

      // Stack lookups in gameActionToMove (PLACE_RING & ELIMINATE_STACK) with 2D hex coords
      hexState.board.stacks.set('1,0,-1', {
        position: { x: 1, y: 0, z: -1 },
        rings: [1, 1],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 1,
      });
      const placeBare = gameActionToMove(
        { type: 'PLACE_RING', playerId: 1, position: { x: 1, y: 0 }, count: 1 },
        hexState
      );
      expect(placeBare.placedOnStack).toBe(true);

      const elimBare = gameActionToMove(
        {
          type: 'ELIMINATE_STACK',
          playerId: 1,
          stackPosition: { x: 1, y: 0 },
          eliminationContext: 'territory',
        },
        hexState
      );
      expect(elimBare.eliminatedRings).toEqual([{ player: 1, count: 2 }]);
    });

    it('throws MoveMappingError when move.to is missing and rejects duplicate-marker full collapse', () => {
      const sqState = createInitialGameState(
        'sq-adapter',
        'square8',
        makePlayers(),
        baseTimeControl
      ) as unknown as EngineGameState;

      const missingToPlace = {
        id: 'bad-p',
        type: 'place_ring',
        player: 1,
        to: undefined,
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 1,
      } as unknown as Move;
      expect(() => moveToGameAction(missingToPlace, sqState)).toThrow(MoveMappingError);

      const missingToMove = {
        id: 'bad-m',
        type: 'move_stack',
        player: 1,
        from: { x: 0, y: 0 },
        to: undefined,
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 2,
      } as unknown as Move;
      expect(() => moveToGameAction(missingToMove, sqState)).toThrow(MoveMappingError);

      // Duplicate positions summing to line.length must NOT classify as COLLAPSE_ALL
      (sqState.board.formedLines as unknown as Array<unknown>).push({
        player: 1,
        positions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
          { x: 3, y: 0 },
        ],
        length: 4,
        direction: { x: 1, y: 0 },
      });
      const dupCollapseMove: Move = {
        id: 'dup-line',
        type: 'choose_line_option',
        player: 1,
        to: { x: 0, y: 0 },
        collapsedMarkers: [
          { x: 0, y: 0 },
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 1, y: 0 },
        ],
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 3,
      };
      const rewardAction = moveToGameAction(dupCollapseMove, sqState);
      expect(rewardAction.type).toBe('CHOOSE_LINE_REWARD');
      if (rewardAction.type === 'CHOOSE_LINE_REWARD') {
        expect(rewardAction.selection).toBe('MINIMUM_COLLAPSE');
      }
    });
  });

  describe('completedTurns', () => {
    it('rejects out-of-range actor seats (JS 32-bit shift wraparound) and validates required rounds upfront', () => {
      // actor=33 previously wrapped 1 << 32 === 1 === bit(1) and falsely returned winner 33
      const wrappedSeat33: TurnEvidence[] = [[33, 1, 1, 1, 1, 0]];
      expect(completedRoundWinner(wrappedSeat33, 1)).toBeUndefined();

      // actor=0 previously wrapped 1 << -1 === -2147483648 and falsely returned winner 0
      const wrappedSeat0: TurnEvidence[] = [[0, -2147483648, -2147483648, 1, -2147483648, 0]];
      expect(completedRoundWinner(wrappedSeat0, 1)).toBeUndefined();

      // recordExplicitAction must reject invalid lpsRoundsRequired even on mid-turn steps
      const before = createInitialGameState(
        'lps-invalid',
        'square8',
        makePlayers(),
        baseTimeControl
      );
      before.gameStatus = 'active';
      before.lpsRoundsRequired = 0;
      const after = { ...before, currentPhase: 'movement' as const };
      const placeMove: Move = {
        id: 'm1',
        type: 'place_ring',
        player: 1,
        to: { x: 3, y: 3 },
        timestamp: new Date(),
        thinkTime: 0,
        moveNumber: 1,
      };
      expect(() => recordExplicitAction(before, placeMove, after)).toThrow(
        'Invalid LPS round count'
      );
    });
  });

  describe('initialState', () => {
    it('clones timeControl/rulesOptions to prevent external mutation and rejects unknown boardType', () => {
      const tc: TimeControl = { initialTime: 300, increment: 5, type: 'blitz' };
      const opts: RulesOptions = { swapRuleEnabled: true, ringsPerPlayer: 12 };
      const state = createInitialGameState('iso-1', 'square8', makePlayers(), tc, true, 42, opts);

      tc.initialTime = 1;
      opts.swapRuleEnabled = false;
      expect(state.timeControl.initialTime).toBe(300);
      expect(state.rulesOptions?.swapRuleEnabled).toBe(true);
      expect(state.createdAt.getTime()).toBe(state.lastMoveAt.getTime());

      expect(() =>
        createInitialGameState(
          'bad-board',
          'unknown_board' as GameState['boardType'],
          makePlayers(),
          baseTimeControl
        )
      ).toThrow(/Unknown boardType/);
    });
  });

  describe('historyHelpers', () => {
    it('handles missing history array gracefully in createHistoryEntry and appendHistoryEntryToState', () => {
      const before = createInitialGameState('hist-1', 'square8', makePlayers(), baseTimeControl);
      const after = createInitialGameState('hist-1', 'square8', makePlayers(), baseTimeControl);
      // Simulate legacy/minimal state missing history array
      (before as unknown as { history?: unknown }).history = undefined;

      const move: Move = {
        id: 'm1',
        type: 'place_ring',
        player: 1,
        to: { x: 2, y: 2 },
        timestamp: new Date(),
        thinkTime: 10,
        moveNumber: 9,
      };

      const normalized = createHistoryEntry(before, after, move, { normalizeMoveNumber: true });
      expect(normalized.moveNumber).toBe(1);
      expect(normalized.action.moveNumber).toBe(1);

      const updated = appendHistoryEntryToState(before, normalized);
      expect(updated.history).toHaveLength(1);
      expect(updated.history[0]).toBe(normalized);
    });
  });

  describe('weirdStateReasons', () => {
    it('rejects unknown/empty runtime reason codes in isSurfaceableWeirdStateReason', () => {
      expect(isSurfaceableWeirdStateReason('ANM_MOVEMENT_FE_BLOCKED')).toBe(true);
      expect(isSurfaceableWeirdStateReason('ANM_LINE_NO_ACTIONS')).toBe(false);
      expect(isSurfaceableWeirdStateReason('ANM_TERRITORY_NO_ACTIONS')).toBe(false);
      expect(isSurfaceableWeirdStateReason('UNKNOWN_CODE' as RulesWeirdStateReasonCode)).toBe(
        false
      );
      expect(isSurfaceableWeirdStateReason('' as RulesWeirdStateReasonCode)).toBe(false);
    });
  });
});
