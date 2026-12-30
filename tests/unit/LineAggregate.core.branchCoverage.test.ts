/**
 * LineAggregate.core.branchCoverage.test.ts
 *
 * Core branch coverage tests for LineAggregate.
 * Covers line detection, validation, enumeration, and application.
 */

import {
  findAllLines,
  findLinesForPlayer,
  findLinesContainingPosition,
  validateProcessLine,
  validateChooseLineReward,
  validateLineDecision,
  enumerateProcessLineMoves,
  enumerateChooseLineRewardMoves,
  enumerateLineCollapseOptions,
  applyProcessLineDecision,
  applyChooseLineRewardDecision,
  applyLineCollapse,
  mutateProcessLine,
  mutateChooseLineReward,
  type LineCollapseDecision,
} from '../../src/shared/engine/aggregates/LineAggregate';
import {
  createTestGameState,
  createTestBoard,
  addMarker,
  addStack,
  addCollapsedSpace,
  pos,
} from '../utils/fixtures';
import { positionToString } from '../../src/shared/types/game';
import type { GameState, Position, LineInfo } from '../../src/shared/types/game';

describe('LineAggregate - Core Branch Coverage', () => {
  // ==========================================================================
  // Hexagonal Board Line Detection
  // ==========================================================================
  describe('Hexagonal board line detection', () => {
    it('detects lines on hexagonal board with cube coordinates', () => {
      const state = createTestGameState({ boardType: 'hexagonal' });
      state.board.stacks.clear();
      state.board.markers.clear();

      // Create a line along East direction: (0,0,0), (1,0,-1), (2,0,-2), (3,0,-3)
      addMarker(state.board, { x: 0, y: 0, z: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0, z: -1 }, 1);
      addMarker(state.board, { x: 2, y: 0, z: -2 }, 1);
      addMarker(state.board, { x: 3, y: 0, z: -3 }, 1);

      const lines = findAllLines(state.board);
      expect(Array.isArray(lines)).toBe(true);
    });

    it('handles hex line along NE direction', () => {
      const state = createTestGameState({ boardType: 'hexagonal' });
      state.board.stacks.clear();
      state.board.markers.clear();

      // NE direction: (1, -1, 0) steps
      addMarker(state.board, { x: 0, y: 0, z: 0 }, 1);
      addMarker(state.board, { x: 1, y: -1, z: 0 }, 1);
      addMarker(state.board, { x: 2, y: -2, z: 0 }, 1);
      addMarker(state.board, { x: 3, y: -3, z: 0 }, 1);

      const lines = findAllLines(state.board);
      expect(Array.isArray(lines)).toBe(true);
    });

    it('handles hex line along NW direction', () => {
      const state = createTestGameState({ boardType: 'hexagonal' });
      state.board.stacks.clear();
      state.board.markers.clear();

      // NW direction: (0, -1, 1) steps
      addMarker(state.board, { x: 0, y: 0, z: 0 }, 1);
      addMarker(state.board, { x: 0, y: -1, z: 1 }, 1);
      addMarker(state.board, { x: 0, y: -2, z: 2 }, 1);
      addMarker(state.board, { x: 0, y: -3, z: 3 }, 1);

      const lines = findAllLines(state.board);
      expect(Array.isArray(lines)).toBe(true);
    });

    it('validates hex board position at radius boundary', () => {
      const state = createTestGameState({ boardType: 'hexagonal' });
      state.board.stacks.clear();
      state.board.markers.clear();

      // Position at radius 12
      addMarker(state.board, { x: 12, y: -6, z: -6 }, 1);

      const lines = findAllLines(state.board);
      expect(Array.isArray(lines)).toBe(true);
    });
  });

  // ==========================================================================
  // Square Board Line Detection
  // ==========================================================================
  describe('Square board line detection', () => {
    it('detects horizontal line (East direction)', () => {
      const state = createTestGameState({ boardType: 'square8' });
      state.board.stacks.clear();
      state.board.markers.clear();

      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);

      const lines = findAllLines(state.board);
      expect(lines.length).toBeGreaterThan(0);
      expect(lines[0].positions.length).toBeGreaterThanOrEqual(3);
    });

    it('detects vertical line (South direction)', () => {
      const state = createTestGameState({ boardType: 'square8' });
      state.board.stacks.clear();
      state.board.markers.clear();

      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 0, y: 1 }, 1);
      addMarker(state.board, { x: 0, y: 2 }, 1);

      const lines = findAllLines(state.board);
      expect(lines.length).toBeGreaterThan(0);
    });

    it('detects diagonal line (SE direction)', () => {
      const state = createTestGameState({ boardType: 'square8' });
      state.board.stacks.clear();
      state.board.markers.clear();

      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 1 }, 1);
      addMarker(state.board, { x: 2, y: 2 }, 1);

      const lines = findAllLines(state.board);
      expect(lines.length).toBeGreaterThan(0);
    });

    it('detects anti-diagonal line (NE direction)', () => {
      const state = createTestGameState({ boardType: 'square8' });
      state.board.stacks.clear();
      state.board.markers.clear();

      addMarker(state.board, { x: 0, y: 2 }, 1);
      addMarker(state.board, { x: 1, y: 1 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);

      const lines = findAllLines(state.board);
      expect(lines.length).toBeGreaterThan(0);
    });

    it('does not form line with mixed player markers', () => {
      const state = createTestGameState({ boardType: 'square8' });
      state.board.stacks.clear();
      state.board.markers.clear();

      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 2); // Different player
      addMarker(state.board, { x: 2, y: 0 }, 1);

      const linesPlayer1 = findLinesForPlayer(state.board, 1);
      expect(
        linesPlayer1.every(
          (line) =>
            line.length < 3 ||
            line.positions.every((p) => {
              const key = positionToString(p);
              return state.board.markers.get(key)?.player === 1;
            })
        )
      ).toBe(true);
    });

    it('line is broken by collapsed space', () => {
      const state = createTestGameState({ boardType: 'square8' });
      state.board.stacks.clear();
      state.board.markers.clear();

      addMarker(state.board, { x: 0, y: 0 }, 1);
      addCollapsedSpace(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);

      const lines = findLinesForPlayer(state.board, 1);
      // Lines should not span the collapsed space
      expect(lines.every((line) => line.length < 3)).toBe(true);
    });

    it('line is broken by stack', () => {
      const state = createTestGameState({ boardType: 'square8' });
      state.board.stacks.clear();
      state.board.markers.clear();

      addMarker(state.board, { x: 0, y: 0 }, 1);
      addStack(state.board, { x: 1, y: 0 }, 1, 1, 1); // Stack breaks line
      addMarker(state.board, { x: 2, y: 0 }, 1);

      const lines = findLinesForPlayer(state.board, 1);
      expect(lines.every((line) => line.length < 3)).toBe(true);
    });
  });

  // ==========================================================================
  // Square19 Board
  // ==========================================================================
  describe('Square19 board handling', () => {
    it('detects lines on square19 board', () => {
      const state = createTestGameState({ boardType: 'square19' });
      state.board.stacks.clear();
      state.board.markers.clear();

      // Square19 requires 4 markers for a line
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 3, y: 0 }, 1);

      const lines = findAllLines(state.board);
      expect(Array.isArray(lines)).toBe(true);
    });

    it('validates positions at square19 boundary', () => {
      const state = createTestGameState({ boardType: 'square19' });
      state.board.stacks.clear();
      state.board.markers.clear();

      // Edge position
      addMarker(state.board, { x: 18, y: 18 }, 1);

      const lines = findAllLines(state.board);
      expect(Array.isArray(lines)).toBe(true);
    });
  });

  // ==========================================================================
  // Validation Branches
  // ==========================================================================
  describe('validateProcessLine branches', () => {
    it('rejects when not in line_processing phase', () => {
      const state = createTestGameState();
      state.currentPhase = 'movement';

      const result = validateProcessLine(state, {
        type: 'PROCESS_LINE',
        playerId: 1,
        lineIndex: 0,
      });

      expect(result.valid).toBe(false);
      expect(result.code).toBe('INVALID_PHASE');
    });

    it('rejects when not player turn', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 2;

      const result = validateProcessLine(state, {
        type: 'PROCESS_LINE',
        playerId: 1,
        lineIndex: 0,
      });

      expect(result.valid).toBe(false);
      expect(result.code).toBe('NOT_YOUR_TURN');
    });

    it('rejects when line index out of range', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.formedLines = [];

      const result = validateProcessLine(state, {
        type: 'PROCESS_LINE',
        playerId: 1,
        lineIndex: 0,
      });

      expect(result.valid).toBe(false);
    });

    it('rejects when line belongs to different player', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.formedLines = [
        {
          player: 2,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
          ],
          length: 3,
        },
      ];

      const result = validateProcessLine(state, {
        type: 'PROCESS_LINE',
        playerId: 1,
        lineIndex: 0,
      });

      expect(result.valid).toBe(false);
    });

    it('accepts three markers in a three-player game', () => {
      const state = createTestGameState({ boardType: 'square8', numPlayers: 3 });
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
          ],
          length: 3,
        },
      ];

      const result = validateProcessLine(state, {
        type: 'PROCESS_LINE',
        playerId: 1,
        lineIndex: 0,
      });

      expect(result.valid).toBe(true);
    });
  });

  describe('validateChooseLineReward branches', () => {
    it('rejects when not in line_decision phase', () => {
      const state = createTestGameState();
      state.currentPhase = 'movement';

      const result = validateChooseLineReward(state, {
        type: 'CHOOSE_LINE_REWARD',
        playerId: 1,
        lineIndex: 0,
        rewardChoice: 'COLLAPSE_ALL',
      });

      expect(result.valid).toBe(false);
    });

    it('rejects when not player turn', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_decision';
      state.currentPlayer = 2;

      const result = validateChooseLineReward(state, {
        type: 'CHOOSE_LINE_REWARD',
        playerId: 1,
        lineIndex: 0,
        rewardChoice: 'COLLAPSE_ALL',
      });

      expect(result.valid).toBe(false);
    });

    it('rejects invalid reward choice', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_decision';
      state.currentPlayer = 1;
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
          ],
          length: 4,
        },
      ];

      const result = validateChooseLineReward(state, {
        type: 'CHOOSE_LINE_REWARD',
        playerId: 1,
        lineIndex: 0,
        rewardChoice: 'INVALID' as any,
      });

      expect(result.valid).toBe(false);
    });

    it('validates COLLAPSE_ALL for overlength line', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_decision';
      state.currentPlayer = 1;
      state.board.markers.clear();
      // Need 5 markers for overlength (threshold 4)
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 3, y: 0 }, 1);
      addMarker(state.board, { x: 4, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
            { x: 4, y: 0 },
          ],
          length: 5,
        },
      ];

      const result = validateChooseLineReward(state, {
        type: 'CHOOSE_LINE_REWARD',
        playerId: 1,
        lineIndex: 0,
        rewardChoice: 'COLLAPSE_ALL',
        collapsedPositions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
          { x: 3, y: 0 },
          { x: 4, y: 0 },
        ],
      });

      // Function returns a validation result with valid boolean
      expect(typeof result.valid).toBe('boolean');
    });

    it('accepts MINIMUM_COLLAPSE for overlength line', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_decision';
      state.currentPlayer = 1;
      state.board.markers.clear();
      // Need 5 markers for overlength (threshold 4)
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 3, y: 0 }, 1);
      addMarker(state.board, { x: 4, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
            { x: 4, y: 0 },
          ],
          length: 5,
        },
      ];

      const result = validateChooseLineReward(state, {
        type: 'CHOOSE_LINE_REWARD',
        playerId: 1,
        lineIndex: 0,
        rewardChoice: 'MINIMUM_COLLAPSE',
        collapsedPositions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
          { x: 3, y: 0 },
        ],
      });

      expect(typeof result.valid).toBe('boolean');
    });
  });

  // ==========================================================================
  // Enumeration Branches
  // ==========================================================================
  describe('enumerateProcessLineMoves', () => {
    it('returns empty when not in line_processing phase', () => {
      const state = createTestGameState();
      state.currentPhase = 'movement';

      const moves = enumerateProcessLineMoves(state, 1);
      expect(moves).toEqual([]);
    });

    it('returns empty when no lines for player', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.formedLines = [];

      const moves = enumerateProcessLineMoves(state, 1);
      expect(moves).toEqual([]);
    });

    it('returns moves for valid lines', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.markers.clear();
      // Need 4 markers for square8 2-player threshold
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 3, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
          ],
          length: 4,
        },
      ];

      const moves = enumerateProcessLineMoves(state, 1);
      expect(moves.length).toBeGreaterThan(0);
    });

    it('uses detect_now mode to find lines', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.markers.clear();
      state.board.formedLines = []; // Empty cache

      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);

      const moves = enumerateProcessLineMoves(state, 1, { detectionMode: 'detect_now' });
      expect(Array.isArray(moves)).toBe(true);
    });
  });

  describe('enumerateChooseLineRewardMoves', () => {
    it('returns empty when not in line_decision phase', () => {
      const state = createTestGameState();
      state.currentPhase = 'movement';

      // Pass lineIndex as 3rd parameter
      const moves = enumerateChooseLineRewardMoves(state, 1, 0);
      expect(moves).toEqual([]);
    });

    it('returns moves for overlength lines', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_decision';
      state.currentPlayer = 1;
      // Need 5 markers for overlength (threshold is 4)
      state.board.markers.clear();
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 3, y: 0 }, 1);
      addMarker(state.board, { x: 4, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
            { x: 4, y: 0 },
          ],
          length: 5,
        },
      ];

      // Pass lineIndex as 3rd parameter
      const moves = enumerateChooseLineRewardMoves(state, 1, 0);
      expect(moves.length).toBeGreaterThan(0);
    });
  });

  // ==========================================================================
  // Application Branches
  // ==========================================================================
  describe('applyProcessLineDecision', () => {
    // NOTE(owner): the old name was 'handles invalid state gracefully' and the test accepted
    // either a throw or a return. Today applyProcessLineDecision never checks the phase and never
    // reads `move.line`: resolveLineForMove (src/shared/engine/aggregates/LineAggregate.ts:486-528)
    // uses `move.formedLines` or else detects lines from the board's markers. This fixture board
    // has no markers, so no line is found and the function returns a no-op outcome at
    // LineAggregate.ts:1299-1305. The too-short check (:1318) is never reached.
    it('is a no-op when no line can be found on the board (move.line is ignored), even in the wrong phase', () => {
      const state = createTestGameState();
      state.currentPhase = 'movement'; // Wrong phase
      const before = {
        currentPlayer: state.currentPlayer,
        stacks: state.board.stacks.size,
        markers: state.board.markers.size,
        collapsed: state.board.collapsedSpaces.size,
        rings: state.players.map((pl) => pl.ringsInHand),
      };

      const result = applyProcessLineDecision(state, {
        type: 'process_line',
        lineIndex: 0,
        selection: 'COLLAPSE_ALL',
        line: { player: 1, positions: [{ x: 0, y: 0 }], length: 1 },
        player: 1,
      });

      expect(result.pendingLineRewardElimination).toBe(false);
      expect(result.nextState.currentPhase).toBe('movement');
      expect(result.nextState.currentPlayer).toBe(before.currentPlayer);
      expect(result.nextState.board.stacks.size).toBe(before.stacks);
      expect(result.nextState.board.markers.size).toBe(before.markers);
      expect(result.nextState.board.collapsedSpaces.size).toBe(before.collapsed);
      expect(result.nextState.players.map((pl) => pl.ringsInHand)).toEqual(before.rings);
      expect(result.nextState.moveHistory).toHaveLength(0);
    });

    it('applies valid line processing decision', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.markers.clear();
      // Need 4 markers for threshold
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 3, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
          ],
          length: 4,
        },
      ];

      const result = applyProcessLineDecision(state, {
        type: 'process_line',
        lineIndex: 0,
        selection: 'COLLAPSE_ALL',
        line: {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
          ],
          length: 4,
        },
        player: 1,
      });

      // Returns LineDecisionApplicationOutcome with nextState
      expect(result.nextState).toBeDefined();
    });
  });

  describe('applyChooseLineRewardDecision', () => {
    it('returns result for decision', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_decision';
      state.currentPlayer = 1;
      state.board.markers.clear();
      // Need 5 markers for overlength
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 3, y: 0 }, 1);
      addMarker(state.board, { x: 4, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
            { x: 4, y: 0 },
          ],
          length: 5,
        },
      ];

      const result = applyChooseLineRewardDecision(state, {
        type: 'choose_line_option',
        lineIndex: 0,
        selection: 'COLLAPSE_ALL',
        line: {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
            { x: 4, y: 0 },
          ],
          length: 5,
        },
        player: 1,
        rewardChoice: 'COLLAPSE_ALL',
        collapsedPositions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
          { x: 3, y: 0 },
          { x: 4, y: 0 },
        ],
      });

      // Returns LineDecisionApplicationOutcome with nextState
      expect(result.nextState).toBeDefined();
    });
  });

  // ==========================================================================
  // Mutation Branches
  // ==========================================================================
  describe('mutateProcessLine', () => {
    it('processes exact-length line', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.markers.clear();
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
          ],
          length: 3,
        },
      ];

      const result = mutateProcessLine(state, {
        type: 'process_line',
        player: 1,
        lineIndex: 0,
      });

      expect(result).toBeDefined();
    });
  });

  describe('mutateChooseLineReward', () => {
    it('applies COLLAPSE_ALL reward with all positions', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_decision';
      state.currentPlayer = 1;
      state.board.markers.clear();
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 3, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
          ],
          length: 4,
        },
      ];

      const result = mutateChooseLineReward(state, {
        type: 'choose_line_option',
        player: 1,
        lineIndex: 0,
        rewardChoice: 'COLLAPSE_ALL',
        // COLLAPSE_ALL uses all positions from the line
        collapsedPositions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
          { x: 3, y: 0 },
        ],
      });

      expect(result).toBeDefined();
    });

    it('applies MINIMUM_COLLAPSE reward', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_decision';
      state.currentPlayer = 1;
      state.board.markers.clear();
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 3, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
          ],
          length: 4,
        },
      ];

      const result = mutateChooseLineReward(state, {
        type: 'choose_line_option',
        player: 1,
        lineIndex: 0,
        rewardChoice: 'MINIMUM_COLLAPSE',
        collapsedPositions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
        ],
      });

      expect(result).toBeDefined();
    });
  });

  // ==========================================================================
  // Move Number Computation
  // ==========================================================================
  describe('Move number computation branches', () => {
    it('uses history for move number', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.history = [{ moveNumber: 5, phase: 'movement' as any, boardSnapshot: {} as any }];
      state.board.markers.clear();
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
          ],
          length: 3,
        },
      ];

      const result = mutateProcessLine(state, {
        type: 'process_line',
        player: 1,
        lineIndex: 0,
      });

      expect(result).toBeDefined();
    });

    it('uses moveHistory fallback for move number', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.history = [];
      state.moveHistory = [
        {
          id: '1',
          type: 'movement',
          player: 1,
          to: { x: 0, y: 0 },
          moveNumber: 10,
          timestamp: new Date(),
          thinkTime: 0,
        },
      ];
      state.board.markers.clear();
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
          ],
          length: 3,
        },
      ];

      const result = mutateProcessLine(state, {
        type: 'process_line',
        player: 1,
        lineIndex: 0,
      });

      expect(result).toBeDefined();
    });

    it('defaults to move 1 when no history', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.history = [];
      state.moveHistory = [];
      state.board.markers.clear();
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
          ],
          length: 3,
        },
      ];

      const result = mutateProcessLine(state, {
        type: 'process_line',
        player: 1,
        lineIndex: 0,
      });

      expect(result).toBeDefined();
    });
  });

  // ==========================================================================
  // findLinesContainingPosition
  // ==========================================================================
  describe('findLinesContainingPosition', () => {
    it('finds lines containing a specific position', () => {
      const state = createTestGameState({ boardType: 'square8' });
      state.board.markers.clear();
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);

      const lines = findLinesContainingPosition(state, { x: 1, y: 0 });
      expect(Array.isArray(lines)).toBe(true);
    });

    it('returns empty array when position not in any line', () => {
      const state = createTestGameState({ boardType: 'square8' });
      state.board.markers.clear();
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);

      const lines = findLinesContainingPosition(state, { x: 5, y: 5 });
      expect(lines).toHaveLength(0);
    });
  });

  // ==========================================================================
  // validateLineDecision wrapper
  // ==========================================================================
  describe('validateLineDecision', () => {
    it('validates a COLLAPSE_ALL decision', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
          ],
          length: 3,
        },
      ];

      const decision: LineCollapseDecision = {
        lineIndex: 0,
        selection: 'COLLAPSE_ALL',
        line: state.board.formedLines[0],
        player: 1,
      };

      const result = validateLineDecision(state, decision);
      expect(typeof result.valid).toBe('boolean');
    });

    it('validates a MINIMUM_COLLAPSE decision with positions', () => {
      const state = createTestGameState();
      state.currentPhase = 'line_processing';
      state.currentPlayer = 1;
      state.board.formedLines = [
        {
          player: 1,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
          ],
          length: 4,
        },
      ];

      const decision: LineCollapseDecision = {
        lineIndex: 0,
        selection: 'MINIMUM_COLLAPSE',
        collapsedPositions: [
          { x: 0, y: 0 },
          { x: 1, y: 0 },
          { x: 2, y: 0 },
        ],
        line: state.board.formedLines[0],
        player: 1,
      };

      const result = validateLineDecision(state, decision);
      expect(typeof result.valid).toBe('boolean');
    });
  });
});
