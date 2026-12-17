/**
 * FAQ Q7-Q8: Line Formation & Collapse - Comprehensive Test Suite
 *
 * Covers:
 * - FAQ Q7: Multiple lines of markers (version-specific length)
 * - FAQ Q8: No rings/stacks to remove when required
 *
 * Rules: §11 (Line Formation & Collapse), RR-CANON-R120 (line length),
 * RR-CANON-R122 (line reward costs ONE ring from the top of a controlled stack).
 *
 * Required line length (getEffectiveLineLengthThreshold):
 * - square8 / hex8: 4 in 2-player games, 3 in 3-4 player games
 * - square19 / hexagonal: 4
 *
 * These tests seed positions by writing to the engine's internal gameState
 * before the first move. GameEngine replaces its state object on every move,
 * so all post-move assertions read engine.getGameState().
 */

import { GameEngine } from '../../src/server/game/GameEngine';
import { BoardType, GameState, Player, TimeControl } from '../../src/shared/types/game';
import { getEffectiveLineLengthThreshold } from '../../src/shared/engine/rulesConfig';
import { createTestPlayer } from '../utils/fixtures';

const LINE_MOVE_TYPES = ['process_line', 'choose_line_option'];

describe('FAQ Q7-Q8: Line Formation & Collapse', () => {
  const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };

  const createPlayers = (count: number, ringsInHand = 18): Player[] =>
    Array.from({ length: count }, (_, i) =>
      createTestPlayer(i + 1, { ringsInHand, eliminatedRings: 0 })
    );

  /** Seed state: clear the board and lay `length` player-1 markers along row y. */
  const seedLine = (gameState: GameState, length: number, y = 0) => {
    gameState.board.markers.clear();
    gameState.board.stacks.clear();
    gameState.board.collapsedSpaces.clear();
    for (let x = 0; x < length; x++) {
      gameState.board.markers.set(`${x},${y}`, {
        position: { x, y },
        player: 1,
        type: 'regular',
      });
    }
  };

  const setStack = (gameState: GameState, x: number, y: number, rings: number[]) => {
    gameState.board.stacks.set(`${x},${y}`, {
      position: { x, y },
      rings,
      stackHeight: rings.length,
      capHeight: rings.length,
      controllingPlayer: rings[0],
    });
  };

  const createEngine = (id: string, boardType: BoardType, players: Player[]) => {
    const engine = new GameEngine(id, boardType, players, timeControl, false);
    const gameState: GameState = (engine as any).gameState;
    return { engine, gameState };
  };

  const startLineProcessing = (gameState: GameState) => {
    gameState.currentPhase = 'line_processing';
    gameState.currentPlayer = 1;
  };

  describe('FAQ Q7: Multiple Lines of Markers (Version-Specific Length)', () => {
    describe('8×8 Version - 4 markers in 2-player games, 3 in 3-4 player games', () => {
      it('should not treat 3 markers as a line in a 2-player game', () => {
        const { engine, gameState } = createEngine('faq-q7-short-2p', 'square8', createPlayers(2));
        expect(getEffectiveLineLengthThreshold('square8', 2)).toBe(4);

        seedLine(gameState, 3);
        setStack(gameState, 3, 3, [1, 1]);
        startLineProcessing(gameState);

        const lineMoves = engine
          .getValidMoves(1)
          .filter((m: any) => LINE_MOVE_TYPES.includes(m.type));
        expect(lineMoves).toHaveLength(0);
      });

      it('should process exact-length line (4 markers, 2-player) with mandatory elimination', async () => {
        // FAQ Q7: exact-length line collapses all markers and costs ONE ring
        // from the top of a controlled stack.
        const { engine, gameState } = createEngine('faq-q7-exact-2p', 'square8', createPlayers(2));

        seedLine(gameState, 4);
        setStack(gameState, 3, 3, [1, 1]);
        startLineProcessing(gameState);

        const lineMoves = engine.getValidMoves(1).filter((m: any) => m.type === 'process_line');
        expect(lineMoves).toHaveLength(1);

        const result = await engine.makeMove(lineMoves[0]);
        expect(result.success).toBe(true);

        const after = engine.getGameState();
        expect(after.players[0].eliminatedRings).toBe(1);
        expect(after.players[0].territorySpaces).toBe(4);
        expect(after.board.stacks.get('3,3')?.stackHeight).toBe(1);
        for (let x = 0; x < 4; x++) {
          expect(after.board.collapsedSpaces.get(`${x},0`)).toBe(1);
          expect(after.board.markers.has(`${x},0`)).toBe(false);
        }
      });

      it('should process exact-length line (3 markers, 3-player) with mandatory elimination', async () => {
        const { engine, gameState } = createEngine('faq-q7-exact-3p', 'square8', createPlayers(3));
        expect(getEffectiveLineLengthThreshold('square8', 3)).toBe(3);

        seedLine(gameState, 3);
        setStack(gameState, 3, 3, [1, 1]);
        startLineProcessing(gameState);

        const lineMoves = engine.getValidMoves(1).filter((m: any) => m.type === 'process_line');
        expect(lineMoves).toHaveLength(1);

        const result = await engine.makeMove(lineMoves[0]);
        expect(result.success).toBe(true);

        const after = engine.getGameState();
        expect(after.players[0].eliminatedRings).toBe(1);
        expect(after.players[0].territorySpaces).toBe(3);
        expect(after.board.stacks.get('3,3')?.stackHeight).toBe(1);
        for (let x = 0; x < 3; x++) {
          expect(after.board.collapsedSpaces.get(`${x},0`)).toBe(1);
        }
      });

      it('should process overlength line (5 markers, 2-player) with two options', async () => {
        // FAQ Q7: overlength line offers Option 1 (collapse all + eliminate one
        // ring) or Option 2 (collapse exactly 4 consecutive markers, no elimination).
        const { engine, gameState } = createEngine(
          'faq-q7-overlength-2p',
          'square8',
          createPlayers(2)
        );

        seedLine(gameState, 5);
        setStack(gameState, 3, 3, [1]);
        startLineProcessing(gameState);

        const options = engine.getValidMoves(1).filter((m: any) => m.type === 'choose_line_option');
        const option1 = options.filter((m: any) => m.collapsedMarkers?.length === 5);
        const option2 = options.filter((m: any) => m.collapsedMarkers?.length === 4);
        expect(option1).toHaveLength(1);
        expect(option2).toHaveLength(2); // x=0..3 or x=1..4

        const result = await engine.makeMove(option2[0]);
        expect(result.success).toBe(true);

        const after = engine.getGameState();
        expect(after.players[0].eliminatedRings).toBe(0);
        expect(after.players[0].territorySpaces).toBe(4);
        expect(after.board.stacks.get('3,3')?.stackHeight).toBe(1);
        expect(after.board.markers.size).toBe(1);
      });
    });

    describe('19×19 Version - 4+ markers required', () => {
      it('should process exact-length line (4 markers) with mandatory elimination', async () => {
        const { engine, gameState } = createEngine('faq-q7-square19-backend', 'square19', [
          createTestPlayer(1, { ringsInHand: 72, eliminatedRings: 0 }),
          createTestPlayer(2, { ringsInHand: 72, eliminatedRings: 0 }),
        ]);
        expect(getEffectiveLineLengthThreshold('square19', 2)).toBe(4);

        seedLine(gameState, 4);
        setStack(gameState, 5, 5, [1, 1, 1]);
        startLineProcessing(gameState);

        const lineMoves = engine.getValidMoves(1).filter((m: any) => m.type === 'process_line');
        expect(lineMoves).toHaveLength(1);

        const result = await engine.makeMove(lineMoves[0]);
        expect(result.success).toBe(true);

        // All 4 markers collapsed; one ring (not the whole cap) eliminated.
        const after = engine.getGameState();
        expect(after.players[0].eliminatedRings).toBe(1);
        expect(after.players[0].territorySpaces).toBe(4);
        expect(after.board.stacks.get('5,5')?.stackHeight).toBe(2);
      });
    });
  });

  describe('FAQ Q8: No Rings/Stacks to Remove When Required', () => {
    it('should collapse an exact-length line, waive the elimination and end the turn when no stack is controlled', async () => {
      // FAQ Q7 edge case 5 / Q8: with no controlled stack the elimination cost
      // is waived (rings in hand are not eligible), the line still becomes
      // territory, and the turn ends.
      const { engine, gameState } = createEngine('faq-q8-backend', 'square8', createPlayers(2));

      seedLine(gameState, 4);
      setStack(gameState, 6, 6, [2]); // opponent only; Blue controls nothing
      startLineProcessing(gameState);

      const lineMoves = engine.getValidMoves(1).filter((m: any) => m.type === 'process_line');
      expect(lineMoves).toHaveLength(1);

      const result = await engine.makeMove(lineMoves[0]);
      expect(result.success).toBe(true);

      const after = engine.getGameState();
      expect(after.players[0].eliminatedRings).toBe(0);
      expect(after.players[0].ringsInHand).toBe(18);
      expect(after.players[0].territorySpaces).toBe(4);
      expect(after.gameStatus).not.toBe('completed');
      expect(after.currentPlayer).toBe(2);
    });

    it('should allow overlength line with Option 2 when no elimination rings available', async () => {
      // FAQ Q8: for overlength lines, Option 2 (minimum collapse, no
      // elimination) is always legal, even with no stacks and no rings.
      const { engine, gameState } = createEngine(
        'faq-q8-option2-backend',
        'square8',
        createPlayers(2)
      );

      seedLine(gameState, 5); // overlength for square8 2-player
      gameState.players[0].ringsInHand = 0;
      startLineProcessing(gameState);

      const option2 = engine
        .getValidMoves(1)
        .filter((m: any) => m.type === 'choose_line_option' && m.collapsedMarkers?.length === 4);
      expect(option2.length).toBeGreaterThan(0);

      const result = await engine.makeMove(option2[0]);
      expect(result.success).toBe(true);

      const after = engine.getGameState();
      expect(after.players[0].eliminatedRings).toBe(0);
      expect(after.players[0].territorySpaces).toBe(4);
      expect(after.board.markers.size).toBe(1);
    });
  });

  describe('Multiple Intersecting Lines', () => {
    it('should process lines one at a time, invalidating intersecting lines', async () => {
      // FAQ Q7: process one line at a time; collapsing one may break others.
      const { engine, gameState } = createEngine(
        'faq-q7-intersecting-backend',
        'square8',
        createPlayers(2)
      );

      gameState.board.markers.clear();
      gameState.board.stacks.clear();

      // Horizontal line y=3, x=2-5 and vertical line x=4, y=1-4 share (4,3).
      // Kept away from the edges so the collapse encloses no territory region.
      for (let x = 2; x < 6; x++) {
        gameState.board.markers.set(`${x},3`, {
          position: { x, y: 3 },
          player: 1,
          type: 'regular',
        });
      }
      for (let y = 1; y < 5; y++) {
        gameState.board.markers.set(`4,${y}`, {
          position: { x: 4, y },
          player: 1,
          type: 'regular',
        });
      }

      setStack(gameState, 0, 7, [1, 1]);
      setStack(gameState, 7, 7, [1]);
      startLineProcessing(gameState);

      const lineMoves1 = engine.getValidMoves(1).filter((m: any) => m.type === 'process_line');
      expect(lineMoves1).toHaveLength(2);

      const result = await engine.makeMove(lineMoves1[0]);
      expect(result.success).toBe(true);

      // One line collapsed (4 spaces, one ring paid). The other lost its shared
      // marker and is now 3 markers, short of a line, so line processing ends.
      const after = engine.getGameState();
      expect(after.players[0].territorySpaces).toBe(4);
      expect(after.players[0].eliminatedRings).toBe(1);
      expect(after.board.collapsedSpaces.get('4,3')).toBe(1);
      expect(after.board.markers.size).toBe(3);
      expect(after.currentPhase).not.toBe('line_processing');
      expect(after.currentPlayer).toBe(2);
    });
  });
});
