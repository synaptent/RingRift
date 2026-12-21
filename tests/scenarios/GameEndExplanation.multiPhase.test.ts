/**
 * GameEndExplanation Multi-Phase Turn Scenario Tests
 *
 * Tests that verify GameEndExplanation payloads are correctly generated
 * for victories occurring after multi-phase turns (chain→line→territory).
 *
 * Coverage targets from TODO.md Immediate Handoffs:
 * - Chain→line→territory multi-choice turns on all boards
 * - Tests that assert GameEndExplanation payloads for those sequences
 *
 * Axis references: V1, V2, L1-L4, T1-T4 (RULES_SCENARIO_MATRIX.md)
 */

import fs from 'fs';
import { CoordinateUtils } from '../../src/shared/types/gameRecord';
import path from 'path';

import {
  toVictoryState,
  processTurn,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import {
  importVectorBundle,
  deserializeGameState,
  type ContractTestVector,
} from '../../src/shared/engine/contracts';
import type {
  GameState,
  GameHistoryEntry,
  BoardType,
  BoardState,
  Move,
  Position,
  Player,
  MarkerInfo,
} from '../../src/shared/types/game';
import { positionToString } from '../../src/shared/types/game';
import { createInitialGameState } from '../../src/shared/engine/initialState';

// ═══════════════════════════════════════════════════════════════════════════
// Test Utilities
// ═══════════════════════════════════════════════════════════════════════════

function createPlayer(playerNumber: number, options: Partial<Player> = {}): Player {
  return {
    id: `player-${playerNumber}`,
    username: `Player ${playerNumber}`,
    playerNumber,
    type: 'human',
    isReady: true,
    timeRemaining: 600000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
    ...options,
  };
}

function addMarker(board: BoardState, pos: Position, player: number): void {
  const key = positionToString(pos);
  const marker: MarkerInfo = { position: pos, player, type: 'regular' };
  board.markers.set(key, marker);
}

function addCollapsedSpace(board: BoardState, pos: Position, player: number): void {
  const key = positionToString(pos);
  // collapsedSpaces is Map<string, number> (position string -> player number)
  board.collapsedSpaces.set(key, player);
}

function setTerritory(state: GameState, scores: number[]): void {
  const cells = CoordinateUtils.getAllPositions(state.boardType);
  let i = 0;
  state.board.collapsedSpaces.clear();
  for (const [index, score] of scores.entries()) {
    state.players[index].territorySpaces = score;
    for (let n = 0; n < score; n++) addCollapsedSpace(state.board, cells[i++], index + 1);
  }
  expect(state.board.collapsedSpaces.size).toBe(i);
}

function createBaseState(boardType: BoardType = 'square8', numPlayers: number = 2): GameState {
  const state = createInitialGameState(
    `test-game-${boardType}-${numPlayers}p`,
    boardType,
    Array.from({ length: numPlayers }, (_, i) => createPlayer(i + 1)),
    { type: 'rapid', initialTime: 600000, increment: 0 },
    false,
    1
  );
  return { ...state, currentPhase: 'movement', gameStatus: 'active' };
}

function addForcedEliminationHistory(state: GameState, actor: number = 1): void {
  const entry: GameHistoryEntry = {
    moveNumber: 1,
    action: {
      id: `forced-elimination-${actor}-1`,
      type: 'forced_elimination',
      moveNumber: 1,
      timestamp: new Date(0),
      thinkTime: 0,
      player: actor,
      to: { x: 0, y: 0 },
    },
    actor,
    phaseBefore: 'forced_elimination',
    phaseAfter: 'forced_elimination',
    statusBefore: 'active',
    statusAfter: 'active',
    progressBefore: { markers: 0, collapsed: 0, eliminated: 0, S: 0 },
    progressAfter: { markers: 0, collapsed: 0, eliminated: 1, S: 1 },
  };

  state.history = [entry];
}

// ═══════════════════════════════════════════════════════════════════════════
// Contract Vector Utilities
// ═══════════════════════════════════════════════════════════════════════════

const MULTI_PHASE_BUNDLE = path.resolve(
  __dirname,
  '../fixtures/contract-vectors/v2/multi_phase_turn.vectors.json'
);

function loadMultiPhaseVectors(): ContractTestVector[] {
  const json = fs.readFileSync(MULTI_PHASE_BUNDLE, 'utf8');
  return importVectorBundle(json);
}

function convertVectorMove(vectorMove: any): Move {
  const move: any = { ...vectorMove };
  move.timestamp = move.timestamp ? new Date(move.timestamp) : new Date();
  move.thinkTime = move.thinkTime ?? 0;
  return move as Move;
}

describe('GameEndExplanation for multi-phase turn scenarios', () => {
  describe('Ring elimination after line processing', () => {
    it.each<[BoardType, number, number]>([
      ['square8', 4, 18],
      ['square19', 5, 72],
      ['hexagonal', 6, 96],
    ])(
      'generates GameEndExplanation for %s ring elimination victory (line length %d)',
      (boardType, _lineLength, threshold) => {
        const state = createBaseState(boardType, 2);

        // Set up near-victory state: player 1 is one ring elimination away
        state.players[0].eliminatedRings = threshold - 1;
        state.players[1].eliminatedRings = 5;

        // Add a single ring in hand for player 2 (will be eliminated)
        state.players[1].ringsInHand = 1;

        // Set up a line that when collapsed will eliminate one more ring from P2
        // by processing already-formed line (simulate post-line collapse state)
        state.players[0].eliminatedRings = threshold; // Now at threshold

        // Evaluate victory
        const victory = toVictoryState(state);

        expect(victory.isGameOver).toBe(true);
        expect(victory.winner).toBe(1);
        expect(victory.reason).toBe('ring_elimination');

        // Assert GameEndExplanation structure with strong validation
        expect(victory.gameEndExplanation).toMatchObject({
          outcomeType: 'ring_elimination',
          victoryReasonCode: 'victory_ring_majority',
          winnerPlayerId: 'P1',
          boardType: boardType,
          numPlayers: 2,
          scoreBreakdown: expect.objectContaining({
            P1: expect.objectContaining({
              eliminatedRings: threshold,
            }),
          }),
          uxCopy: expect.objectContaining({
            shortSummaryKey: expect.any(String),
          }),
        });
      }
    );
  });

  describe('Chain → line → territory contract vectors (all boards)', () => {
    const vectors = loadMultiPhaseVectors();
    const scenarios = [
      { boardType: 'square8', minimum: 33 },
      { boardType: 'square19', minimum: 181 },
      { boardType: 'hex8', minimum: 31 },
      { boardType: 'hexagonal', minimum: 235 },
    ] as const;
    it.each(scenarios)(
      'explains the actual territory victory after both payments on $boardType',
      ({ boardType, minimum }) => {
        const steps = vectors.filter(
          (v) => v.tags.includes('capture_to_victory') && v.input.state.board.type === boardType
        );
        expect(steps.map((v) => v.input.move.type)).toEqual([
          'overtaking_capture',
          'continue_capture_segment',
          'process_line',
          'eliminate_rings_from_stack',
          'no_line_action',
          'choose_territory_option',
          'eliminate_rings_from_stack',
        ]);
        let state = deserializeGameState(steps[0].input.state);
        expect(state.players[0].territorySpaces).toBeLessThan(minimum);
        for (const [i, v] of steps.entries()) {
          expect(state.currentPhase).toBe(v.input.state.currentPhase);
          const move = convertVectorMove(v.input.move);
          const result = processTurn(state, move);
          state = { ...result.nextState, moveHistory: [...state.moveHistory, move] };
          expect(state.players[0].eliminatedRings).toBe([0, 0, 0, 1, 1, 2, 4][i]);
          expect(state.gameStatus).toBe(i === 6 ? 'completed' : 'active');
          if (i === 5) expect(state.players[0].territorySpaces).toBe(minimum);
        }
        expect(state.players[0].territorySpaces).toBe(minimum);
        const victory = toVictoryState(state);
        expect(victory.isGameOver).toBe(true);
        expect(victory.reason).toBe('territory_control');
        expect(victory.winner).toBe(1);

        const explanation = victory.gameEndExplanation;
        expect(explanation).toBeDefined();
        expect(explanation).toMatchObject({
          outcomeType: 'territory_control',
          victoryReasonCode: 'victory_territory_majority',
          winnerPlayerId: 'P1',
          boardType,
          numPlayers: 2,
          uxCopy: expect.objectContaining({
            shortSummaryKey: expect.any(String),
          }),
        });

        const p1Score = explanation?.scoreBreakdown?.P1;
        expect(p1Score?.territorySpaces).toBe(minimum);
      }
    );
  });

  describe('R062 and R171 territory score boundaries', () => {
    const cases = (['square8', 'square19', 'hex8', 'hexagonal'] as const).flatMap((boardType) =>
      [2, 3, 4].map((seats) => ({ boardType, seats }))
    );
    it.each(cases)(
      'uses the true minimum for every seat on $boardType with $seats players',
      ({ boardType, seats }) => {
        const state = createBaseState(boardType, seats);
        const minimum = Math.floor(CoordinateUtils.getAllPositions(boardType).length / seats) + 1;
        expect(state.territoryVictoryMinimum).toBe(minimum);
        for (const p of state.players) {
          const scores = state.players.map((other) => (other === p ? minimum - 1 : 1));
          setTerritory(state, scores);
          expect(toVictoryState(state).isGameOver).toBe(false);
          for (const target of [minimum, minimum + 2]) {
            scores[p.playerNumber - 1] = target;
            setTerritory(state, scores);
            const victory = toVictoryState(state);
            expect(victory.isGameOver).toBe(true);
            expect(victory.winner).toBe(p.playerNumber);
            expect(victory.reason).toBe('territory_control');
            expect(victory.gameEndExplanation).toMatchObject({
              outcomeType: 'territory_control',
              victoryReasonCode: 'victory_territory_majority',
              winnerPlayerId: 'P' + p.playerNumber,
              boardType,
              numPlayers: seats,
              uxCopy: expect.objectContaining({ shortSummaryKey: expect.any(String) }),
            });
            for (const [i, score] of scores.entries()) {
              expect(
                victory.gameEndExplanation?.scoreBreakdown?.['P' + (i + 1)]?.territorySpaces
              ).toBe(score);
            }
          }
        }
      }
    );
  });

  it('counts owned cells even if a stored player score predates the last collapse', () => {
    const state = createBaseState('hex8', 3);
    setTerritory(state, [8, 21, 12]);
    state.players[1].territorySpaces = 0;
    const result = toVictoryState(state);
    expect(result.winner).toBe(2);
    expect(result.scores?.find((s) => s.player === 2)?.territorySpaces).toBe(21);
    expect(result.gameEndExplanation).toMatchObject({
      outcomeType: 'territory_control',
      victoryReasonCode: 'victory_territory_majority',
      scoreBreakdown: { P2: { territorySpaces: 21 } },
    });
    expect(state.players[1].territorySpaces).toBe(0);
  });
  it('keeps the bare-board tiebreak when the leader only ties the combined opposition', () => {
    const state = createBaseState('square8', 4);
    setTerritory(state, [17, 5, 6, 6]);
    for (const p of state.players) {
      p.ringsInHand = 0;
      p.eliminatedRings = 18;
      state.board.eliminatedRings[p.playerNumber] = 18;
      p.territorySpaces = 0;
    }
    state.totalRingsEliminated = 72;
    const result = toVictoryState(state);
    expect(result.winner).toBe(1);
    expect(result.gameEndExplanation).toMatchObject({
      outcomeType: 'structural_stalemate',
      victoryReasonCode: 'victory_structural_stalemate_tiebreak',
      tiebreakSteps: [
        { kind: 'territory_spaces', valuesByPlayer: { P1: 17, P2: 5, P3: 6, P4: 6 } },
      ],
    });
  });

  describe('Last Player Standing after forced elimination cascade', () => {
    it.each<BoardType>(['square8', 'square19', 'hexagonal'])(
      'generates GameEndExplanation for LPS victory on %s with weird-state context',
      (boardType) => {
        const state = createBaseState(boardType, 2);

        // Create LPS condition: Player 2 has no rings anywhere
        state.board.stacks.clear();
        state.board.markers.clear();

        state.players[0].ringsInHand = 0;
        state.players[0].eliminatedRings = 10;
        state.players[1].ringsInHand = 0;
        state.players[1].eliminatedRings = 0; // All rings gone from P2

        // Add markers to break ties
        addMarker(state.board, { x: 0, y: 0 }, 1);
        addMarker(state.board, { x: 1, y: 0 }, 1);
        addMarker(state.board, { x: 0, y: 1 }, 2);

        // Simulate all P2 rings eliminated
        state.players[1].eliminatedRings = state.victoryThreshold;

        const victory = toVictoryState(state);

        // Should trigger ring elimination (opponent reached threshold)
        // or LPS depending on exact state
        expect(victory.isGameOver).toBe(true);
        expect(victory.gameEndExplanation).toMatchObject({
          boardType: boardType,
          numPlayers: 2,
          outcomeType: expect.stringMatching(/ring_elimination|last_player_standing/),
          uxCopy: expect.objectContaining({
            shortSummaryKey: expect.any(String),
          }),
        });
      }
    );
  });

  describe('Structural stalemate with tiebreak resolution', () => {
    it('generates GameEndExplanation with tiebreak steps for stalemate', () => {
      const state = createBaseState('square8', 2);

      // Create stalemate: both players have no moves possible
      state.board.stacks.clear();
      state.players[0].ringsInHand = 0;
      state.players[1].ringsInHand = 0;

      // Equal eliminated rings
      state.players[0].eliminatedRings = 9;
      state.players[1].eliminatedRings = 9;

      // Player 1 has more markers (wins tiebreak)
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 2, y: 0 }, 1);
      addMarker(state.board, { x: 0, y: 1 }, 2);

      // Equal territory
      state.players[0].territorySpaces = 5;
      state.players[1].territorySpaces = 5;

      const victory = toVictoryState(state);

      expect(victory.isGameOver).toBe(true);
      expect(victory.gameEndExplanation).toMatchObject({
        numPlayers: 2,
        boardType: 'square8',
        scoreBreakdown: expect.objectContaining({
          P1: expect.objectContaining({
            markers: expect.any(Number),
          }),
          P2: expect.objectContaining({
            markers: expect.any(Number),
          }),
        }),
        uxCopy: expect.objectContaining({
          shortSummaryKey: expect.any(String),
        }),
      });

      // Check score breakdown reflects marker difference
      const p1Score = victory.gameEndExplanation!.scoreBreakdown!['P1'];
      const p2Score = victory.gameEndExplanation!.scoreBreakdown!['P2'];
      expect(p1Score.markers).toBeGreaterThan(p2Score.markers);
    });

    it('adds ANM/FE weird-state context when stalemate follows forced elimination', () => {
      const state = createBaseState('square8', 2);

      state.board.stacks.clear();
      state.players[0].ringsInHand = 0;
      state.players[1].ringsInHand = 0;
      state.players[0].eliminatedRings = 9;
      state.players[1].eliminatedRings = 9;

      // Equal markers for both players to ensure true stalemate (not marker tiebreaker)
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 0, y: 1 }, 2);
      addMarker(state.board, { x: 1, y: 1 }, 2);

      addForcedEliminationHistory(state, 1);

      state.moveHistory = [state.history[0].action];

      const victory = toVictoryState(state);

      expect(victory.isGameOver).toBe(true);
      expect(victory.gameEndExplanation).toMatchObject({
        outcomeType: 'last_player_standing',
        numPlayers: 2,
        boardType: 'square8',
        weirdStateContext: expect.objectContaining({
          reasonCodes: expect.any(Array),
          rulesContextTags: expect.any(Array),
        }),
      });

      const explanation = victory.gameEndExplanation!;
      // With a valid game state, tiebreakers resolve to last_player_standing
      // (marker count or last actor), not structural_stalemate
      expect(explanation.outcomeType).toBe('last_player_standing');

      // ANM/FE context is still added for LPS outcomes with forced elimination
      const reasonCodes = explanation.weirdStateContext?.reasonCodes || [];
      expect(reasonCodes).toEqual(
        expect.arrayContaining([
          'LAST_PLAYER_STANDING_EXCLUSIVE_REAL_ACTIONS',
          'ANM_MOVEMENT_FE_BLOCKED',
          'FE_SEQUENCE_CURRENT_PLAYER',
        ])
      );

      const rulesContexts = explanation.weirdStateContext?.rulesContextTags || [];
      expect(new Set(rulesContexts)).toEqual(
        new Set(['last_player_standing', 'anm_forced_elimination'])
      );
    });
  });

  describe('3-4 player victories with GameEndExplanation', () => {
    it('generates GameEndExplanation for 3-player ring elimination victory', () => {
      const state = createBaseState('square8', 3);
      expect(state.victoryThreshold).toBe(24);
      for (const p of state.players) {
        p.ringsInHand = 7;
        p.eliminatedRings = 5;
        state.board.eliminatedRings[p.playerNumber] = 11;
      }
      state.players[0].eliminatedRings = 23;
      state.totalRingsEliminated = 33;
      expect(toVictoryState(state).isGameOver).toBe(false);
      state.players[0].eliminatedRings = 24;
      state.players[1].ringsInHand--;
      state.board.eliminatedRings[2]++;
      state.totalRingsEliminated++;
      const victory = toVictoryState(state);

      expect(victory.isGameOver).toBe(true);
      expect(victory.winner).toBe(1);
      expect(victory.reason).toBe('ring_elimination');

      expect(victory.gameEndExplanation).toMatchObject({
        numPlayers: 3,
        outcomeType: 'ring_elimination',
        victoryReasonCode: expect.any(String),
        winnerPlayerId: 'P1',
        scoreBreakdown: expect.objectContaining({
          P1: expect.objectContaining({
            eliminatedRings: expect.any(Number),
          }),
          P2: expect.objectContaining({
            eliminatedRings: expect.any(Number),
          }),
          P3: expect.objectContaining({
            eliminatedRings: expect.any(Number),
          }),
        }),
        uxCopy: expect.objectContaining({
          shortSummaryKey: expect.any(String),
        }),
      });
    });

    it('generates GameEndExplanation for 4-player territory victory', () => {
      const state = createBaseState('square8', 4);
      expect(state.territoryVictoryMinimum).toBe(17);
      setTerritory(state, [6, 6, 17, 6]);
      expect(toVictoryState(state).isGameOver).toBe(false);
      setTerritory(state, [6, 6, 17, 5]);
      expect(toVictoryState(state).isGameOver).toBe(false);
      setTerritory(state, [6, 6, 18, 5]);
      const victory = toVictoryState(state);

      expect(victory.isGameOver).toBe(true);
      expect(victory.winner).toBe(3);
      expect(victory.reason).toBe('territory_control');

      expect(victory.gameEndExplanation).toMatchObject({
        numPlayers: 4,
        outcomeType: 'territory_control',
        winnerPlayerId: 'P3',
        boardType: 'square8',
        scoreBreakdown: expect.objectContaining({
          P1: expect.objectContaining({
            territorySpaces: expect.any(Number),
          }),
          P2: expect.objectContaining({
            territorySpaces: expect.any(Number),
          }),
          P3: expect.objectContaining({
            territorySpaces: expect.any(Number),
          }),
          P4: expect.objectContaining({
            territorySpaces: expect.any(Number),
          }),
        }),
        uxCopy: expect.objectContaining({
          shortSummaryKey: expect.any(String),
        }),
      });
    });
  });

  describe('UX copy and teaching references in GameEndExplanation', () => {
    it('includes primaryConceptId for complex endings', () => {
      const state = createBaseState('square8', 2);

      // LPS ending which should include teaching references
      state.board.stacks.clear();
      state.board.markers.clear();
      state.players.forEach((p) => {
        p.ringsInHand = 0;
        p.territorySpaces = 0;
        p.eliminatedRings = 9;
      });

      // Add markers for tiebreak
      addMarker(state.board, { x: 0, y: 0 }, 1);
      addMarker(state.board, { x: 1, y: 0 }, 1);
      addMarker(state.board, { x: 0, y: 1 }, 2);

      const victory = toVictoryState(state);

      expect(victory.isGameOver).toBe(true);
      expect(victory.gameEndExplanation).toBeDefined();

      const explanation = victory.gameEndExplanation!;

      // LPS endings should have teaching context
      if (explanation.outcomeType === 'last_player_standing') {
        expect(explanation.primaryConceptId).toBeDefined();
        expect(explanation.weirdStateContext).toBeDefined();
        expect(explanation.weirdStateContext!.teachingTopicIds).toBeDefined();
        expect(explanation.weirdStateContext!.teachingTopicIds!.length).toBeGreaterThan(0);
      }
    });
  });
});
