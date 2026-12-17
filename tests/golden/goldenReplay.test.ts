/**
 * Golden Replay Tests
 *
 * Runs curated golden game fixtures through the replay system and verifies
 * structural invariants hold at every step.
 *
 * These tests serve as high-confidence regression tests for the rules engine
 * and provide end-to-end parity verification between TS and Python engines.
 */

import {
  loadGoldenGames,
  getGoldenGamesDir,
  replayAndAssertInvariants,
  assertFinalStateMatchesOutcome,
  checkAllInvariants,
} from './goldenReplayHelpers';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { reconstructStateAtMoveLegacy } from '../../src/shared/engine/legacy/legacyReplayHelpers';
import { positionToString, type Move } from '../../src/shared/types/game';
import { games, toRecord } from '../utils/differentialRecords';

describe('Golden Replay Tests', () => {
  const goldenGamesDir = getGoldenGamesDir();
  const files = loadGoldenGames(goldenGamesDir);
  // Preserve the original five 2025 records byte for byte as negative controls.
  // Only these exact records have a known incomplete or illegal ending.
  const historical: Record<string, string> = {
    'captures_square8_2p_272ed96f.json':
      '1f7b69bfa0442f6b7b75aafbc6734ff4d4c7d15f94662e7d9fec3ecba232c0f5',
    'captures_square8_2p_8840e2e0.json':
      '7b9694e8abe84f2f9d3dfc3535b3cd4c309f4f06f6b93d62250de0ef706628f0',
    'captures_square8_2p_8916c9a6.json':
      'bcae679616672e8b3223fdffc0982ef0350290fed3d5936666f381790baf7048',
    'fullgame_hex8_2p_f6bb4e8e.json':
      'a1609fea4f6a940a8682a8e1d300f8577794d2de9e904803122fee3dc071619d',
    'smoke_hex8_2p_mjk8qhtj.json':
      '596ae866fc7db633b1c6b843a2dabb06a0a79231718e7af3af1008a42ee1437f',
  };
  const originals = files.filter(({ info }) => Object.hasOwn(historical, info.filename));
  it('retains all five historical regression cases', () => {
    expect(originals.map(({ info }) => info.filename).sort()).toEqual(
      Object.keys(historical).sort()
    );
  });
  it.each(originals)('rejects the historical result in $info.filename', ({ info, record }) => {
    const bytes = readFileSync(join(goldenGamesDir, info.filename));
    expect(createHash('sha256').update(bytes).digest('hex')).toBe(historical[info.filename]);
    const result = replayAndAssertInvariants(record);
    expect(result.invariantViolations).toEqual([]);
    expect(result.success).toBe(false);
    expect(result.finalState).toBeNull();
    if (info.category === 'fullgame') {
      expect(result.error).toMatch(/move 47.*no_territory_action/);
      const choices = getValidMoves(result.stateAtMove.get(46)!);
      expect(choices.filter((m) => m.type === 'choose_territory_option')).toHaveLength(2);
      // Independently preserve the later phase violation. Only compatibility
      // playback can pass the earlier illegal no-action to reach this point.
      const before = reconstructStateAtMoveLegacy(record, 111);
      expect(before.currentPhase).toBe('territory_processing');
      expect(record.moves[111].type).toBe('forced_elimination');
      expect(() => processTurn(before, record.moves[111] as unknown as Move)).toThrow(
        /forced_elimination.*territory_processing/
      );
      return;
    }
    const wrongOrigin = info.filename.includes('272ed96f')
      ? 15
      : info.filename.includes('8916c9a6')
        ? 11
        : undefined;
    if (wrongOrigin) {
      expect(result.error).toContain('Cannot replay move ' + wrongOrigin + '.');
      expect(result.error).toContain('Must move the stack just placed');
      const position = result.stateAtMove.get(wrongOrigin - 1)!;
      expect(position.mustMoveFromStackKey).toBeDefined();
      expect(position.mustMoveFromStackKey).not.toBe(
        positionToString(record.moves[wrongOrigin - 1].from!)
      );
    } else {
      expect(result.error).toBe(
        'Cannot replay move ' + record.totalMoves + '. Recorded score disagrees with the board.'
      );
    }
    // Historical playback still reproduces the incomplete ending, which
    // cannot qualify as a completed board result even in compatibility mode.
    const legacy = reconstructStateAtMoveLegacy(record, record.totalMoves);
    expect(legacy.moveHistory).toHaveLength(record.totalMoves);
    expect(legacy.gameStatus).toBe('active');
    expect(legacy.currentPhase).toBe(
      info.category === 'captures' ? 'chain_capture' : 'line_processing'
    );
    expect(assertFinalStateMatchesOutcome(legacy, record)).toEqual(
      expect.arrayContaining([
        expect.objectContaining({
          invariant: 'INV-FINAL-STATE',
          details: expect.stringContaining('Incomplete board result'),
        }),
      ])
    );
  });

  const goldenGames = files.filter(({ info }) => !Object.hasOwn(historical, info.filename));
  for (const game of games) {
    const record = toRecord(game);
    goldenGames.push({
      record,
      info: {
        filename: record.id,
        category: 'differential',
        description: 'Complete trajectory',
        boardType: record.boardType,
        numPlayers: record.numPlayers,
        expectedOutcome: record.outcome,
      },
    });
  }

  describe('Structural Invariants', () => {
    describe.each(goldenGames)('$info.filename', ({ record }) => {
      it('verifies every step and the recorded ending in one strict replay', () => {
        const result = replayAndAssertInvariants(record);
        expect(result.error).toBeUndefined();
        expect(result.invariantViolations.slice(0, 5)).toEqual([]);
        expect(result.success).toBe(true);
        expect(result.stateAtMove.size).toBe(record.totalMoves + 1);
        expect(result.finalState).not.toBeNull();
        expect(assertFinalStateMatchesOutcome(result.finalState!, record)).toEqual([]);
      }, 120_000);
    });
  });

  it('covers all twelve board and player combinations and each board victory condition', () => {
    const fixtures = goldenGames.filter(({ info }) => info.category === 'differential');
    const combinations = new Set(
      fixtures.map(({ record }) => `${record.boardType}-${record.numPlayers}`)
    );
    expect(combinations.size).toBe(12);
    const outcomes = new Set(fixtures.map(({ record }) => record.outcome));
    expect(outcomes).toEqual(
      new Set(['last_player_standing', 'territory_control', 'ring_elimination'])
    );
  });
});

describe('Golden Replay Helpers Unit Tests', () => {
  describe('checkAllInvariants', () => {
    it('should detect invalid phase', () => {
      // Create a minimal mock state with invalid phase
      const mockState = {
        boardType: 'square8' as const,
        currentPhase: 'invalid_phase' as never,
        gameStatus: 'active' as const,
        currentPlayer: 0,
        players: [{ playerNumber: 0, eliminatedRings: 0, ringsInHand: 18 }],
        board: {
          stacks: new Map(),
          markers: new Map(),
        },
        moveHistory: [],
      };

      // @ts-expect-error - intentionally passing incomplete state for testing
      const violations = checkAllInvariants(mockState, 0);

      expect(violations.some((v) => v.invariant === 'INV-PHASE-VALID')).toBe(true);
    });

    it('should detect invalid current player', () => {
      const mockState = {
        boardType: 'square8' as const,
        currentPhase: 'movement' as const,
        gameStatus: 'active' as const,
        currentPlayer: 99, // Invalid
        players: [{ playerNumber: 0, eliminatedRings: 0, ringsInHand: 18 }],
        board: {
          stacks: new Map(),
          markers: new Map(),
        },
        moveHistory: [],
      };

      // @ts-expect-error - intentionally passing incomplete state for testing
      const violations = checkAllInvariants(mockState, 0);

      expect(violations.some((v) => v.invariant === 'INV-ACTIVE-PLAYER')).toBe(true);
    });

    it('should detect negative ring counts', () => {
      const mockState = {
        boardType: 'square8' as const,
        currentPhase: 'movement' as const,
        gameStatus: 'active' as const,
        currentPlayer: 0,
        players: [
          { playerNumber: 0, eliminatedRings: -5, ringsInHand: 18 }, // Invalid
        ],
        board: {
          stacks: new Map(),
          markers: new Map(),
        },
        moveHistory: [],
      };

      // @ts-expect-error - intentionally passing incomplete state for testing
      const violations = checkAllInvariants(mockState, 0);

      expect(violations.some((v) => v.invariant === 'INV-PLAYER-RINGS')).toBe(true);
    });
  });

  describe('loadGoldenGames', () => {
    it('should return empty array for non-existent directory', () => {
      const result = loadGoldenGames('/non/existent/path');
      expect(result).toEqual([]);
    });
  });
});
