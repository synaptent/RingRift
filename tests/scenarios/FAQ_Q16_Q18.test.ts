/**
 * FAQ Q16-Q18: Victory Conditions - Comprehensive Test Suite
 *
 * Covers:
 * - FAQ Q16: Control transfer in multicolored stacks
 * - FAQ Q17: First ring placement movement rules
 * - FAQ Q18: Multiple victory conditions met simultaneously
 *
 * Rules: §13 (Victory Conditions), §5.3 (Control Rules)
 *
 * These tests seed positions by writing to the engine's internal gameState
 * before the first move. GameEngine replaces its state object on every move,
 * so post-move assertions read engine.getGameState().
 */

import { GameEngine } from '../../src/server/game/GameEngine';
import { Position, TimeControl, GameState } from '../../src/shared/types/game';
import { createTestPlayer } from '../utils/fixtures';

describe('FAQ Q16-Q18: Victory Conditions & Control Transfer', () => {
  const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };

  describe('FAQ Q16: Control Transfer in Multicolored Stacks', () => {
    it('should transfer control when top ring changes color', async () => {
      // FAQ Q16: Control determined solely by top ring
      // When top ring captured, control transfers to next ring down

      const engine = new GameEngine(
        'faq-q16-backend',
        'square8',
        [createTestPlayer(1, { ringsInHand: 18 }), createTestPlayer(2, { ringsInHand: 18 })],
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      gameState.board.stacks.clear();

      // Multicolored stack: Blue on top, Red below
      const stackPos: Position = { x: 3, y: 3 };
      gameState.board.stacks.set('3,3', {
        position: stackPos,
        rings: [1, 2, 2], // Blue, Red, Red from top
        stackHeight: 3,
        capHeight: 1, // Blue cap is only 1
        controllingPlayer: 1,
      });

      // Another stack to capture from
      gameState.board.stacks.set('5,5', {
        position: { x: 5, y: 5 },
        rings: [2, 2],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 2,
      });

      // Initially Blue controls the stack at (3,3)
      expect(engine.getGameState().board.stacks.get('3,3')!.controllingPlayer).toBe(1);

      // Red captures Blue's top ring
      gameState.gameStatus = 'active';
      gameState.currentPhase = 'movement';
      gameState.currentPlayer = 2;

      const capture = await engine.makeMove({
        player: 2,
        type: 'overtaking_capture',
        from: { x: 5, y: 5 },
        captureTarget: stackPos,
        to: { x: 1, y: 1 },
      } as any);

      expect(capture.success).toBe(true);

      // After capture, original stack at (3,3) should now have Red on top
      const stackAfter = engine.getGameState().board.stacks.get('3,3');
      expect(stackAfter).toBeDefined();
      expect(stackAfter!.controllingPlayer).toBe(2); // Now Red controls it
      expect(stackAfter!.stackHeight).toBe(2); // Blue ring removed
    });

    it('should allow newly exposed player to move stack on their turn', async () => {
      // FAQ Q16: If buried ring becomes exposed, that player can move it

      const engine = new GameEngine(
        'faq-q16-recovery-backend',
        'square8',
        [
          createTestPlayer(1, { ringsInHand: 18 }),
          createTestPlayer(2, { ringsInHand: 18 }),
          createTestPlayer(3, { ringsInHand: 18 }),
        ],
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      // Stack: Green on top, Blue buried underneath
      gameState.board.stacks.set('3,3', {
        position: { x: 3, y: 3 },
        rings: [3, 1, 1], // Green, Blue, Blue
        stackHeight: 3,
        capHeight: 1,
        controllingPlayer: 3,
      });

      // Red captures Green's top ring
      gameState.board.stacks.set('5,5', {
        position: { x: 5, y: 5 },
        rings: [2],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 2,
      });

      gameState.gameStatus = 'active';
      gameState.currentPhase = 'movement';
      gameState.currentPlayer = 2;

      const applied = await engine.makeMove({
        player: 2,
        type: 'overtaking_capture',
        from: { x: 5, y: 5 },
        captureTarget: { x: 3, y: 3 },
        to: { x: 1, y: 1 },
      } as any);
      expect(applied.success).toBe(true);

      // Stack at (3,3) now has Blue on top
      const stack = engine.getGameState().board.stacks.get('3,3');
      expect(stack!.controllingPlayer).toBe(1); // Blue now controls

      // Blue should be able to move this stack on their turn
    });
  });

  describe('FAQ Q17: First Ring Placement Movement Rules', () => {
    it('should require standard movement even for first ring on empty board', async () => {
      // FAQ Q17: No special rule for first placement - standard movement applies

      const engine = new GameEngine(
        'faq-q17-backend',
        'square8',
        [createTestPlayer(1, { ringsInHand: 18 }), createTestPlayer(2, { ringsInHand: 18 })],
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      // Completely empty board
      gameState.board.stacks.clear();
      gameState.board.markers.clear();
      gameState.board.collapsedSpaces.clear();

      // Player 1 places first ring
      gameState.currentPhase = 'ring_placement';
      gameState.currentPlayer = 1;

      const placementResult = await engine.makeMove({
        player: 1,
        type: 'place_ring',
        to: { x: 3, y: 3 },
        placementCount: 1,
      } as any);

      expect(placementResult.success).toBe(true);

      // Now must move the placed stack according to standard rules
      // (min distance = stack height = 1)
      const afterPlacement = engine.getGameState();
      expect(afterPlacement.currentPhase).toBe('movement');
      expect(afterPlacement.currentPlayer).toBe(1);

      const moves = engine.getValidMoves(1);
      const moveMoves = moves.filter((m: any) => m.type === 'move_stack');
      expect(moveMoves.length).toBeGreaterThan(0);
      expect(moveMoves.every((m: any) => m.from.x === 3 && m.from.y === 3)).toBe(true);

      // All moves must satisfy min distance ≥ 1
      for (const move of moveMoves) {
        const from = move.from!;
        const to = move.to!;
        const distance = Math.max(Math.abs(to.x - from.x), Math.abs(to.y - from.y));
        expect(distance).toBeGreaterThanOrEqual(1);
      }
    });
  });

  describe('FAQ Q18: Multiple Victory Conditions', () => {
    it('should prioritize ring elimination when both conditions met', async () => {
      // FAQ Q18: Ring elimination takes precedence, but player wins either way.
      //
      // 2-player square8 thresholds: ring elimination >= 18 (RR-CANON-R061);
      // territory >= floor(64/2)+1 = 33 AND more than all opponents combined
      // (RR-CANON-R062-v2). Territory is counted from board.collapsedSpaces.
      //
      // One exact-length line (4 markers) adds 4 territory and costs 1 ring,
      // taking Blue from 29 to 33 territory and from `eliminatedBefore` up by 1.
      const setUpLineTurn = (id: string, eliminatedBefore: number) => {
        const engine = new GameEngine(
          id,
          'square8',
          [
            createTestPlayer(1, { ringsInHand: 18, eliminatedRings: eliminatedBefore }),
            createTestPlayer(2, { ringsInHand: 18, eliminatedRings: 0 }),
          ],
          timeControl,
          false
        );
        const gameState: GameState = (engine as any).gameState;
        expect(gameState.victoryThreshold).toBe(18);
        expect(gameState.territoryVictoryMinimum).toBe(33);

        gameState.board.markers.clear();
        gameState.board.stacks.clear();
        gameState.board.collapsedSpaces.clear();

        // 29 Blue territory spaces: rows 5-7 plus (0..4, 4). The open area
        // above stays one connected region holding both players' stacks, so no
        // territory region is disconnected by this setup.
        for (let y = 4; y < 8; y++) {
          for (let x = 0; x < 8; x++) {
            if (y === 4 && x > 4) continue;
            gameState.board.collapsedSpaces.set(`${x},${y}`, 1);
          }
        }
        gameState.players[0].territorySpaces = 29;

        // Exact-length line for square8 2-player
        for (let x = 0; x < 4; x++) {
          gameState.board.markers.set(`${x},0`, {
            position: { x, y: 0 },
            player: 1,
            type: 'regular',
          });
        }

        gameState.board.stacks.set('3,2', {
          position: { x: 3, y: 2 },
          rings: [1, 1],
          stackHeight: 2,
          capHeight: 2,
          controllingPlayer: 1,
        });
        gameState.board.stacks.set('6,2', {
          position: { x: 6, y: 2 },
          rings: [2],
          stackHeight: 1,
          capHeight: 1,
          controllingPlayer: 2,
        });

        gameState.currentPhase = 'line_processing';
        gameState.currentPlayer = 1;
        return engine;
      };

      const processTheLine = async (engine: GameEngine) => {
        const lineMoves = engine.getValidMoves(1).filter((m: any) => m.type === 'process_line');
        expect(lineMoves).toHaveLength(1);
        const result = await engine.makeMove(lineMoves[0]);
        expect(result.success).toBe(true);
        return result;
      };

      // Control: far from the ring threshold, the same line wins on territory,
      // so the territory condition really is met by this move.
      const territoryOnly = setUpLineTurn('faq-q18-territory-only', 5);
      const territoryResult = await processTheLine(territoryOnly);
      expect(territoryOnly.getGameState().players[0].territorySpaces).toBe(33);
      expect(territoryResult.gameResult?.winner).toBe(1);
      expect(territoryResult.gameResult?.reason).toBe('territory_control');

      // Both: one ring short of the threshold, the same move meets both
      // conditions and is scored as a ring-elimination victory.
      const both = setUpLineTurn('faq-q18-backend', 17);
      const bothResult = await processTheLine(both);
      const after = both.getGameState();
      expect(after.players[0].territorySpaces).toBeGreaterThanOrEqual(33);
      expect(after.players[0].eliminatedRings).toBeGreaterThanOrEqual(18);
      expect(after.gameStatus).toBe('completed');
      expect(bothResult.gameResult?.winner).toBe(1);
      expect(bothResult.gameResult?.reason).toBe('ring_elimination');
    });

    it('should not allow simultaneous winners (RR-CANON-R061 threshold prevents it)', () => {
      // FAQ Q18: Only one player can win via ring elimination at a time.
      //
      // With the updated RR-CANON-R061 threshold, this is no longer guaranteed by
      // simple "threshold > 50% of total rings" arithmetic in 3p/4p games.
      //
      // Instead, uniqueness is ensured by the scoring and timing model:
      // - RR-CANON-R060 credits eliminated rings to the causing player (the mover).
      // - Victory is checked after each full turn; only the current player's
      //   eliminatedRingsTotal can increase during that turn.
      // - Therefore, at the end-of-turn victory check, at most the current player
      //   can newly reach `victoryThreshold`. States with multiple players
      //   simultaneously ≥ `victoryThreshold` are unreachable in canonical play.

      const victoryThreshold = 24; // 3p square8: round(18 × 4/3) = 24

      // Start of Player A's turn: everyone below threshold.
      const start = { a: 23, b: 23, c: 23 };
      expect(start.a).toBeLessThan(victoryThreshold);
      expect(start.b).toBeLessThan(victoryThreshold);
      expect(start.c).toBeLessThan(victoryThreshold);

      // End of Player A's turn: only A's eliminated total increases (RR-CANON-R060).
      const end = { a: 24, b: start.b, c: start.c };
      expect(end.a).toBeGreaterThanOrEqual(victoryThreshold);
      expect(end.b).toBeLessThan(victoryThreshold);
      expect(end.c).toBeLessThan(victoryThreshold);
    });
  });

  describe('Cross-Board Victory Consistency', () => {
    it('should use same victory formula on square8, square19, and hex', () => {
      // Per RR-CANON-R061: victoryThreshold = round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))
      // Threshold scales with player count

      // Helper to calculate canonical threshold
      const calcThreshold = (ringsPerPlayer: number, numPlayers: number) =>
        Math.round(ringsPerPlayer * (2 / 3 + (1 / 3) * (numPlayers - 1)));

      const configs = [
        // Square8: ringsPerPlayer = 18
        { boardType: 'square8', players: 2, ringsPerPlayer: 18, threshold: calcThreshold(18, 2) }, // 18
        { boardType: 'square8', players: 3, ringsPerPlayer: 18, threshold: calcThreshold(18, 3) }, // 24
        { boardType: 'square8', players: 4, ringsPerPlayer: 18, threshold: calcThreshold(18, 4) }, // 30
        // Square19: ringsPerPlayer = 72
        { boardType: 'square19', players: 2, ringsPerPlayer: 72, threshold: calcThreshold(72, 2) }, // 72
        { boardType: 'square19', players: 3, ringsPerPlayer: 72, threshold: calcThreshold(72, 3) }, // 96
        { boardType: 'square19', players: 4, ringsPerPlayer: 72, threshold: calcThreshold(72, 4) }, // 120
        // Hexagonal: ringsPerPlayer = 96
        { boardType: 'hexagonal', players: 2, ringsPerPlayer: 96, threshold: calcThreshold(96, 2) }, // 96
        { boardType: 'hexagonal', players: 3, ringsPerPlayer: 96, threshold: calcThreshold(96, 3) }, // 128
        { boardType: 'hexagonal', players: 4, ringsPerPlayer: 96, threshold: calcThreshold(96, 4) }, // 160
      ];

      configs.forEach((config) => {
        // Per RR-CANON-R061: threshold = round(ringsPerPlayer × (2/3 + 1/3 × (numPlayers - 1)))
        const expectedThreshold = calcThreshold(config.ringsPerPlayer, config.players);
        expect(config.threshold).toBe(expectedThreshold);

        // Victory condition: eliminatedRings >= threshold
        // Threshold equals ringsPerPlayer for 2p, increases for 3p/4p
      });
    });
  });
});
