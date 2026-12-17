/**
 * FAQ Q1-Q6: Basic Mechanics - Comprehensive Test Suite
 *
 * Covers:
 * - FAQ Q1: Stack splitting/rearranging
 * - FAQ Q2: Minimum jump requirements
 * - FAQ Q3: Capture landing distance
 * - FAQ Q4: Rings under captured top ring
 * - FAQ Q5: Multiple ring capture from one stack
 * - FAQ Q6: Overtaking vs Elimination distinction
 *
 * Rules: §5 (Stack Mechanics), §8 (Movement), §9-10 (Captures)
 *
 * These tests seed positions by writing to the engine's internal gameState
 * before the first move. GameEngine replaces its state object on every move,
 * so post-move assertions read engine.getGameState().
 */

import { GameEngine } from '../../src/server/game/GameEngine';
import { Position, Player, TimeControl, GameState, RingStack } from '../../src/shared/types/game';
import { createTestPlayer } from '../utils/fixtures';

describe('FAQ Q1-Q6: Basic Mechanics', () => {
  const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };

  const createBasePlayers = (): Player[] => [
    createTestPlayer(1, { ringsInHand: 18 }),
    createTestPlayer(2, { ringsInHand: 18 }),
  ];

  describe('FAQ Q1: Cannot Split or Rearrange Stack Order', () => {
    it('should maintain ring order in stacks - cannot rearrange', () => {
      // FAQ Q1: Once stacked, order is fixed
      // New rings always go to bottom, captured rings always from top

      const engine = new GameEngine(
        'faq-q1-backend',
        'square8',
        createBasePlayers(),
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      // Create a multi-colored stack
      const stackPos: Position = { x: 3, y: 3 };
      gameState.board.stacks.set('3,3', {
        position: stackPos,
        rings: [1, 2, 1, 2], // Blue, Red, Blue, Red from top
        stackHeight: 4,
        capHeight: 1, // Only top Blue ring
        controllingPlayer: 1,
      });

      // Verify ring order is preserved
      const stack = engine.getGameState().board.stacks.get('3,3');
      expect(stack!.rings).toEqual([1, 2, 1, 2]);

      // Cannot split: The stack moves as a unit
      // Cannot rearrange: Order is immutable

      // This is a structural property - there's no "rearrange" action
      const moves = engine.getValidMoves(1);
      const rearrangeMoves = moves.filter((m: any) => m.type === 'rearrange_stack');
      expect(rearrangeMoves.length).toBe(0); // No such move type exists
    });

    it('should add captured rings to bottom of capturing stack', async () => {
      // FAQ Q1: Overtaken rings always go to bottom

      const engine = new GameEngine(
        'faq-q1-capture-backend',
        'square8',
        createBasePlayers(),
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      gameState.board.stacks.clear();

      // Blue stack
      gameState.board.stacks.set('2,2', {
        position: { x: 2, y: 2 },
        rings: [1, 1], // Two Blue
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 1,
      });

      // Red stack to capture
      gameState.board.stacks.set('4,4', {
        position: { x: 4, y: 4 },
        rings: [2],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 2,
      });

      gameState.gameStatus = 'active';
      gameState.currentPhase = 'movement';
      gameState.currentPlayer = 1;

      const result = await engine.makeMove({
        player: 1,
        type: 'overtaking_capture',
        from: { x: 2, y: 2 },
        captureTarget: { x: 4, y: 4 },
        to: { x: 6, y: 6 },
      } as any);

      expect(result.success).toBe(true);

      // New stack should have Red ring at BOTTOM
      const allStacks: RingStack[] = Array.from(engine.getGameState().board.stacks.values());
      const newStack = allStacks.find((s) => s.controllingPlayer === 1);
      expect(newStack).toBeDefined();
      expect(newStack!.rings).toEqual([1, 1, 2]); // Blue, Blue, Red - Red at bottom
    });
  });

  describe('FAQ Q2: Minimum Jump Requirements', () => {
    describe('Stack Height = Distance Requirement', () => {
      it('should require height-1 stack to move ≥1 space', () => {
        const engine = new GameEngine(
          'faq-q2-h1-backend',
          'square8',
          createBasePlayers(),
          timeControl,
          false
        );
        const engineAny: any = engine;
        const gameState = engineAny.gameState;

        gameState.board.stacks.set('3,3', {
          position: { x: 3, y: 3 },
          rings: [1],
          stackHeight: 1,
          capHeight: 1,
          controllingPlayer: 1,
        });

        gameState.currentPhase = 'movement';
        gameState.currentPlayer = 1;

        const moves = engine.getValidMoves(1);
        const moveMoves = moves.filter(
          (m: any) => m.type === 'move_stack' || m.type === 'move_stack'
        );

        // All moves must be at least distance 1
        moveMoves.forEach((move: any) => {
          const distance = Math.max(
            Math.abs(move.to.x - move.from.x),
            Math.abs(move.to.y - move.from.y)
          );
          expect(distance).toBeGreaterThanOrEqual(1);
        });
      });

      it('should require height-4 stack to move ≥4 spaces', () => {
        const engine = new GameEngine(
          'faq-q2-h4-backend',
          'square8',
          createBasePlayers(),
          timeControl,
          false
        );
        const engineAny: any = engine;
        const gameState = engineAny.gameState;

        gameState.board.stacks.set('3,3', {
          position: { x: 3, y: 3 },
          rings: [1, 1, 1, 1],
          stackHeight: 4,
          capHeight: 4,
          controllingPlayer: 1,
        });

        gameState.currentPhase = 'movement';
        gameState.currentPlayer = 1;

        const moves = engine.getValidMoves(1);
        const moveMoves = moves.filter(
          (m: any) => m.type === 'move_stack' || m.type === 'move_stack'
        );

        // All moves must be at least distance 4 (Chebyshev)
        moveMoves.forEach((move: any) => {
          const distance = Math.max(
            Math.abs(move.to.x - move.from.x),
            Math.abs(move.to.y - move.from.y)
          );
          expect(distance).toBeGreaterThanOrEqual(4);
        });
      });
    });

    describe('Markers Count Toward Distance', () => {
      it('should count markers when calculating minimum distance', async () => {
        // FAQ Q2: Both empty spaces AND markers count toward distance
        // Per Section 3.2 of rules: opponent markers are FLIPPED when crossed
        // Use single intermediate marker to avoid triggering line collapse
        // (4 consecutive markers would form a line on square8 where lineLength=4)

        const engine = new GameEngine(
          'faq-q2-markers-backend',
          'square8',
          createBasePlayers(),
          timeControl,
          false
        );
        const engineAny: any = engine;
        const gameState = engineAny.gameState;

        gameState.board.stacks.set('2,2', {
          position: { x: 2, y: 2 },
          rings: [1, 1],
          stackHeight: 2,
          capHeight: 2,
          controllingPlayer: 1,
        });

        // Place ONE marker in path - it counts toward distance calculation
        // Using only one marker so we don't trigger line collapse after movement
        // (departure marker + 1 flipped marker = 2 markers, less than lineLength=4)
        gameState.board.markers.set('3,3', {
          position: { x: 3, y: 3 },
          player: 2,
          type: 'regular',
        });

        gameState.currentPhase = 'movement';
        gameState.currentPlayer = 1;

        const moves = engine.getValidMoves(1);

        // Stack height = 2, so minimum distance = 2
        // Path (2,2) -> (3,3) -> (4,4) has distance 2 (≥2, valid)
        // (3,3) has an opponent marker but is intermediate, so we can cross it
        const moveTo44 = moves.find((m: any) => m.to?.x === 4 && m.to?.y === 4);
        expect(moveTo44).toBeDefined();

        // Verify closer spots are NOT valid (would violate min distance)
        // (3,3) has a marker so we can't land there anyway
        const moveTo33 = moves.find((m: any) => m.to?.x === 3 && m.to?.y === 3);
        expect(moveTo33).toBeUndefined(); // Can't land ON a marker

        // Execute the valid move to (4,4)
        const result = await engine.makeMove(moveTo44!);
        expect(result.success).toBe(true);

        // Per Section 3.2: Opponent marker at intermediate position is FLIPPED
        // The marker at (3,3) should now belong to player 1
        expect(gameState.board.markers.get('3,3')?.player).toBe(1);

        // A new marker is left at the departure position (2,2) for player 1
        expect(gameState.board.markers.get('2,2')?.player).toBe(1);
      });
    });
  });

  describe('FAQ Q3: Landing Distance Flexibility During Captures', () => {
    it('should allow landing on any valid space beyond target (not just first)', async () => {
      // FAQ Q3: Can choose landing distance beyond captured piece

      const engine = new GameEngine(
        'faq-q3-backend',
        'square19',
        [createTestPlayer(1, { ringsInHand: 72 }), createTestPlayer(2, { ringsInHand: 72 })],
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      gameState.board.stacks.clear();

      // Blue stack height 3
      gameState.board.stacks.set('5,5', {
        position: { x: 5, y: 5 },
        rings: [1, 1, 1],
        stackHeight: 3,
        capHeight: 3,
        controllingPlayer: 1,
      });

      // Red target
      gameState.board.stacks.set('8,8', {
        position: { x: 8, y: 8 },
        rings: [2],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 2,
      });

      gameState.gameStatus = 'active';
      gameState.currentPhase = 'movement';
      gameState.currentPlayer = 1;

      // Can land on (9,9), (10,10), (11,11), etc. - not forced to first space
      const toLanding11 = await engine.makeMove({
        player: 1,
        type: 'overtaking_capture',
        from: { x: 5, y: 5 },
        captureTarget: { x: 8, y: 8 },
        to: { x: 11, y: 11 }, // Land 3 spaces beyond target
      } as any);

      expect(toLanding11.success).toBe(true);

      // Stack should be at chosen landing position
      const finalStack = engine.getGameState().board.stacks.get('11,11');
      expect(finalStack).toBeDefined();
      expect(finalStack!.stackHeight).toBe(4); // 3 Blue + 1 Red captured
    });
  });

  describe('FAQ Q4: Rings Under Captured Top Ring', () => {
    it('should leave remaining rings when only top is captured', async () => {
      // FAQ Q4: Only the top ring is Overtaken; the rest stay in place

      const engine = new GameEngine(
        'faq-q4-backend',
        'square8',
        createBasePlayers(),
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      gameState.board.stacks.clear();

      // Blue attacker - capHeight 2 so that the capture is legal under §10.1
      gameState.board.stacks.set('2,2', {
        position: { x: 2, y: 2 },
        rings: [1, 1],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 1,
      });

      // Red target with multiple rings
      gameState.board.stacks.set('3,3', {
        position: { x: 3, y: 3 },
        rings: [2, 2, 1], // Red, Red, Blue from top
        stackHeight: 3,
        capHeight: 2, // Red cap height is 2
        controllingPlayer: 2,
      });

      gameState.gameStatus = 'active';
      gameState.currentPhase = 'movement';
      gameState.currentPlayer = 1;

      const result = await engine.makeMove({
        player: 1,
        type: 'overtaking_capture',
        from: { x: 2, y: 2 },
        captureTarget: { x: 3, y: 3 },
        to: { x: 4, y: 4 },
      } as any);

      expect(result.success).toBe(true);

      // Original stack at (3,3) should still exist with remaining rings
      const remainingStack = engine.getGameState().board.stacks.get('3,3');
      expect(remainingStack).toBeDefined();
      expect(remainingStack!.stackHeight).toBe(2); // Lost one ring
      expect(remainingStack!.rings).toEqual([2, 1]); // Red, Blue
      expect(remainingStack!.controllingPlayer).toBe(2); // Still Red (new top)

      // Capturing stack should have the captured ring appended at the bottom
      const capturingStack = engine.getGameState().board.stacks.get('4,4');
      expect(capturingStack).toBeDefined();
      expect(capturingStack!.stackHeight).toBe(3); // 2 Blue + 1 Red captured
      expect(capturingStack!.rings).toEqual([1, 1, 2]); // Blue, Blue, Red - captured at bottom
    });
  });

  describe('FAQ Q5: Multiple Ring Capture from One Stack', () => {
    it('should capture only one ring per jump segment', async () => {
      // FAQ Q5: Single jump segment captures only the top ring
      // Rules §§8.2, 10.1, 10.2:
      // - Distance from start to landing must be ≥ stackHeight.
      // - Attacker.capHeight must be ≥ target.capHeight.
      // - Only the top ring of the target is captured per segment.

      const engine = new GameEngine(
        'faq-q5-single-backend',
        'square8',
        createBasePlayers(),
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      gameState.board.stacks.clear();

      // Blue attacker with height/capHeight 3 so that:
      // - Cap-height requirement vs a 3-high Red cap is satisfied.
      // - Distance requirement can be met by landing 3 steps away.
      gameState.board.stacks.set('2,2', {
        position: { x: 2, y: 2 },
        rings: [1, 1, 1],
        stackHeight: 3,
        capHeight: 3,
        controllingPlayer: 1,
      });

      // Red target with 3 rings (capHeight 3)
      gameState.board.stacks.set('3,3', {
        position: { x: 3, y: 3 },
        rings: [2, 2, 2],
        stackHeight: 3,
        capHeight: 3,
        controllingPlayer: 2,
      });

      gameState.gameStatus = 'active';
      gameState.currentPhase = 'movement';
      gameState.currentPlayer = 1;

      const applied = await engine.makeMove({
        player: 1,
        type: 'overtaking_capture',
        from: { x: 2, y: 2 },
        captureTarget: { x: 3, y: 3 },
        // Landing at (5,5) is Chebyshev distance 3 from (2,2),
        // satisfying the "≥ stackHeight" requirement for height 3.
        to: { x: 5, y: 5 },
      } as any);
      expect(applied.success).toBe(true);

      // Target should still have 2 rings (only one ring captured from the stack)
      const target = engine.getGameState().board.stacks.get('3,3');
      expect(target).toBeDefined();
      expect(target!.stackHeight).toBe(2);

      // Capturing stack should have gained exactly 1 ring
      const capturer = engine.getGameState().board.stacks.get('5,5');
      expect(capturer).toBeDefined();
      expect(capturer!.stackHeight).toBe(4); // 3 original + 1 captured
      expect(capturer!.rings).toEqual([1, 1, 1, 2]); // captured Red ring appended at bottom
    });

    it('should allow multiple captures from same stack via reversal/cycles', async () => {
      // FAQ Q5: Can capture multiple rings from the same stack through chain
      // (180° reversal or cyclic patterns).
      //
      // Requirements:
      // - Each segment must satisfy capHeight and distance rules.
      // - Each segment captures only the top ring.
      // - Chain may revisit the same target stack and capture again.

      const engine = new GameEngine(
        'faq-q5-multiple-backend',
        'square8',
        createBasePlayers(),
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      gameState.board.stacks.clear();

      // Blue stack with height/capHeight 3 so that:
      // - Initial capture over a 3-high Red cap is legal.
      // - Distance requirement (≥ 3) is satisfied by landing 3 steps away.
      gameState.board.stacks.set('2,2', {
        position: { x: 2, y: 2 },
        rings: [1, 1, 1],
        stackHeight: 3,
        capHeight: 3,
        controllingPlayer: 1,
      });

      // Red target with 3 rings
      gameState.board.stacks.set('2,3', {
        position: { x: 2, y: 3 },
        rings: [2, 2, 2],
        stackHeight: 3,
        capHeight: 3,
        controllingPlayer: 2,
      });

      gameState.gameStatus = 'active';
      gameState.currentPhase = 'movement';
      gameState.currentPlayer = 1;

      // First capture: from (2,2) over (2,3) to (2,5)
      const first = await engine.makeMove({
        player: 1,
        type: 'overtaking_capture',
        from: { x: 2, y: 2 },
        captureTarget: { x: 2, y: 3 },
        to: { x: 2, y: 5 }, // distance 3 from start, ≥ stackHeight
      } as any);

      // Chain should continue with 180° reversal / cyclic options available.
      // We let GameEngine + CaptureAggregate enumerate the legal
      // follow-ups; some of those may revisit (2,3) and capture from it again.
      expect(first.success).toBe(true);
      expect(engine.getGameState().board.stacks.get('2,3')?.stackHeight).toBe(2);

      // (2,3) is the only target, so every continuation revisits it.
      expect(engine.getGameState().currentPhase).toBe('chain_capture');
      let segments = 1;
      while (engine.getGameState().currentPhase === 'chain_capture') {
        const chainMoves = engine
          .getValidMoves(1)
          .filter((m: any) => m.type === 'continue_capture_segment');
        expect(chainMoves.length).toBeGreaterThan(0);
        expect(
          chainMoves.every((m: any) => m.captureTarget.x === 2 && m.captureTarget.y === 3)
        ).toBe(true);

        const result = await engine.makeMove(chainMoves[0]);
        expect(result.success).toBe(true);
        segments++;
      }

      // The same stack was jumped more than once, one ring per segment.
      expect(segments).toBeGreaterThanOrEqual(2);
      const targetHeight = engine.getGameState().board.stacks.get('2,3')?.stackHeight ?? 0;
      expect(targetHeight).toBe(3 - segments);
    });
  });

  describe('FAQ Q6: Overtaking vs Elimination Distinction', () => {
    it('should keep overtaken rings in play (not count toward victory)', async () => {
      // FAQ Q6: Overtaking keeps rings on board

      const engine = new GameEngine(
        'faq-q6-overtake-backend',
        'square8',
        createBasePlayers(),
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      gameState.board.stacks.clear();

      gameState.board.stacks.set('3,3', {
        position: { x: 3, y: 3 },
        rings: [1],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 1,
      });

      gameState.board.stacks.set('4,4', {
        position: { x: 4, y: 4 },
        rings: [2],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 2,
      });

      const initialEliminated = gameState.players[0].eliminatedRings;

      gameState.gameStatus = 'active';
      gameState.currentPhase = 'movement';
      gameState.currentPlayer = 1;

      const result = await engine.makeMove({
        player: 1,
        type: 'overtaking_capture',
        from: { x: 3, y: 3 },
        captureTarget: { x: 4, y: 4 },
        to: { x: 5, y: 5 },
      } as any);
      expect(result.success).toBe(true);

      // Eliminated count should NOT increase (overtaking ≠ elimination)
      const after = engine.getGameState();
      expect(after.players[0].eliminatedRings).toBe(initialEliminated);
      expect(after.players[1].eliminatedRings).toBe(0);

      // Red ring still in play (at bottom of Blue stack)
      const stack = after.board.stacks.get('5,5');
      expect(stack!.rings).toContain(2); // Red ring present
    });

    it('should count eliminated rings toward victory threshold', async () => {
      // FAQ Q6: Only elimination counts toward victory. 2-player square8
      // threshold is 18 (RR-CANON-R061: equal to the starting ring supply).

      const engine = new GameEngine(
        'faq-q6-elim-backend',
        'square8',
        createBasePlayers(),
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState: GameState = engineAny.gameState;
      expect(gameState.victoryThreshold).toBe(18);

      // Blue one ring short of victory via elimination
      gameState.players[0].eliminatedRings = 17;

      // Exact-length line (4 markers for square8 2-player): it must collapse
      // and costs one ring, which is an Elimination.
      gameState.board.markers.clear();
      for (let x = 0; x < 4; x++) {
        gameState.board.markers.set(`${x},0`, {
          position: { x, y: 0 },
          player: 1,
          type: 'regular',
        });
      }

      gameState.board.stacks.set('5,5', {
        position: { x: 5, y: 5 },
        rings: [1, 1],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 1,
      });

      gameState.currentPhase = 'line_processing';
      gameState.currentPlayer = 1;

      const lineMoves = engine.getValidMoves(1).filter((m: any) => m.type === 'process_line');
      expect(lineMoves).toHaveLength(1);

      const result = await engine.makeMove(lineMoves[0]);
      expect(result.success).toBe(true);

      // One ring eliminated: 17 + 1 = 18, reaching the threshold
      const after = engine.getGameState();
      expect(after.players[0].eliminatedRings).toBe(18);

      // Should trigger victory by ring elimination
      expect(after.gameStatus).toBe('completed');
      expect(result.gameResult?.winner).toBe(1);
      expect(result.gameResult?.reason).toBe('ring_elimination');
    });
  });

  describe('Unified Movement Landing Rule', () => {
    it('should allow landing on any valid space beyond markers (not just first)', async () => {
      // FAQ Q2-Q3: Unified rule - can land anywhere valid beyond markers

      const engine = new GameEngine(
        'faq-q2-q3-unified-backend',
        'square19',
        [createTestPlayer(1, { ringsInHand: 72 }), createTestPlayer(2, { ringsInHand: 72 })],
        timeControl,
        false
      );
      const engineAny: any = engine;
      const gameState = engineAny.gameState;

      gameState.board.stacks.set('5,5', {
        position: { x: 5, y: 5 },
        rings: [1, 1],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 1,
      });

      // Place markers in path
      gameState.board.markers.set('6,6', {
        position: { x: 6, y: 6 },
        player: 2,
        type: 'regular',
      });

      gameState.currentPhase = 'movement';
      gameState.currentPlayer = 1;

      const moves = engine.getValidMoves(1);

      // Should have multiple landing options beyond the marker
      const landingOptions = moves.filter((m: any) => {
        // Must be on diagonal from (5,5) through (6,6)
        if (!m.to) return false;
        const dx = m.to.x - 5;
        const dy = m.to.y - 5;
        return dx === dy && dx > 0; // Diagonal, beyond start
      });

      // Should have options at (7,7), (8,8), (9,9), etc.
      expect(landingOptions.length).toBeGreaterThan(1);
    });
  });
});
