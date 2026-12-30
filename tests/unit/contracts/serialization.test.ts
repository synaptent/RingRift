/**
 * Serialization Utilities Unit Tests
 *
 * Tests for contracts/serialization.ts covering:
 * - serializeBoardState / deserializeBoardState
 * - serializeGameState / deserializeGameState
 * - gameStateToJson / jsonToGameState
 * - createTestVector
 * - computeStateDiff
 */

import {
  serializeBoardState,
  deserializeBoardState,
  serializeGameState,
  deserializeGameState,
  gameStateToJson,
  jsonToGameState,
  createTestVector,
  computeStateDiff,
} from '../../../src/shared/engine/contracts/serialization';
import { validateMove } from '../../../src/shared/engine/contracts/validators';
import type {
  BoardState,
  GameState,
  Move,
  RingStack,
  MarkerInfo,
  RulesOptions,
} from '../../../src/shared/types/game';

import { createInitialGameState } from '../../../src/shared/engine/initialState';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../../../src/shared/engine/serviceMove';

describe('serialization', () => {
  // Helper to create a minimal board state
  const createMinimalBoardState = (): BoardState =>
    ({
      type: 'square8',
      size: 8,
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: { 1: 0, 2: 0 },
    }) as BoardState;

  // Helper to create a populated board state
  const createPopulatedBoardState = (): BoardState => {
    const stacks = new Map<string, RingStack>();
    stacks.set('3,3', {
      position: { x: 3, y: 3 },
      rings: [1, 2, 1],
      stackHeight: 3,
      capHeight: 1,
      controllingPlayer: 1,
    });
    stacks.set('4,4', {
      position: { x: 4, y: 4 },
      rings: [2, 2],
      stackHeight: 2,
      capHeight: 2,
      controllingPlayer: 2,
    });

    const markers = new Map<string, MarkerInfo>();
    markers.set('5,5', {
      position: { x: 5, y: 5 },
      player: 1,
      type: 'regular',
    });
    markers.set('6,6', {
      position: { x: 6, y: 6 },
      player: 2,
      type: 'collapsed',
    });

    const collapsedSpaces = new Map<string, number>();
    collapsedSpaces.set('7,7', 1);

    return {
      type: 'square8',
      size: 8,
      stacks,
      markers,
      collapsedSpaces,
      territories: new Map(),
      formedLines: [
        {
          player: 1,
          length: 4,
          positions: [
            { x: 0, y: 0 },
            { x: 1, y: 0 },
            { x: 2, y: 0 },
            { x: 3, y: 0 },
          ],
          direction: { x: 1, y: 0 },
        },
      ],
      eliminatedRings: { 1: 2, 2: 3 },
    } as BoardState;
  };

  // Helper to create a minimal game state
  const createMinimalGameState = (): GameState =>
    ({
      id: 'game-123',
      boardType: 'square8',
      board: createMinimalBoardState(),
      players: [
        {
          id: 'p1',
          username: 'Player1',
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
          username: 'Player2',
          type: 'human',
          playerNumber: 2,
          isReady: true,
          timeRemaining: 600000,
          ringsInHand: 18,
          eliminatedRings: 0,
          territorySpaces: 0,
        },
      ],
      currentPlayer: 1,
      currentPhase: 'ring_placement',
      moveHistory: [],
      history: [],
      gameStatus: 'active',
      winner: undefined,
      timeControl: { initialTime: 600, increment: 5, type: 'rapid' },
      spectators: [],
      createdAt: new Date('2024-01-01'),
      lastMoveAt: new Date('2024-01-01'),
      isRated: true,
      maxPlayers: 2,
      totalRingsInPlay: 36,
      totalRingsEliminated: 0,
      victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
      territoryVictoryThreshold: 33,
      territoryVictoryMinimum: 33,
      lpsRoundsRequired: 3,
    }) as GameState;

  // Helper to create a game state with moves
  const createGameStateWithMoves = (): GameState => {
    const state = createMinimalGameState();
    state.board = createPopulatedBoardState();
    state.moveHistory = [
      {
        id: 'move-1',
        type: 'place_ring',
        player: 1,
        to: { x: 3, y: 3 },
        timestamp: new Date('2024-01-01T10:00:00Z'),
        thinkTime: 1500,
        moveNumber: 1,
      } as Move,
      {
        id: 'move-2',
        type: 'place_ring',
        player: 2,
        to: { x: 4, y: 4 },
        timestamp: new Date('2024-01-01T10:00:30Z'),
        thinkTime: 2000,
        moveNumber: 2,
      } as Move,
    ];
    state.totalRingsEliminated = 5;
    return state;
  };

  describe('snapshot isolation', () => {
    it('keeps in-memory timestamps valid for the import preview', () => {
      const saved = serializeGameState(createGameStateWithMoves());
      const restored = deserializeGameState(saved);
      for (const move of [saved.moveHistory[0], restored.moveHistory[0]]) {
        expect(validateMove(move)).toMatchObject({ success: true });
        expect(move.timestamp).toBeInstanceOf(Date);
      }
    });

    it('can still export and restore a game without native structuredClone', () => {
      const native = globalThis.structuredClone;
      try {
        Object.defineProperty(globalThis, 'structuredClone', {
          value: undefined,
          writable: true,
          configurable: true,
        });
        const game = createGameStateWithMoves();
        game.turnPoints = { points: [3, 1], ringsAtTurnStart: 7 };
        game.realMoves = { idle: [2], solo: 1, soloTurns: 1 };
        const saved = serializeGameState(game);
        const restored = deserializeGameState(saved);
        expect(restored.moveHistory[0].timestamp).toBeInstanceOf(Date);
        saved.moveHistory[0].to.x = 6;
        saved.board.formedLines?.pop();
        saved.turnPoints?.points.pop();
        saved.realMoves?.idle.pop();
        expect(restored.board.formedLines).toHaveLength(1);
        expect(restored.turnPoints?.points).toEqual([3, 1]);
        expect(restored.realMoves?.idle).toEqual([2]);
        expect(restored.moveHistory[0].to).toEqual({ x: 3, y: 3 });
      } finally {
        globalThis.structuredClone = native;
      }
    });

    it.each(['standard', 'joined', 'top', 'bottom'] as const)(
      'keeps a %s step independent of edits to exported and restored histories',
      (choice) => {
        const base = createMinimalGameState();
        const rules: RulesOptions =
          choice === 'joined'
            ? { boardEdges: 'joined' }
            : choice === 'standard'
              ? {}
              : { leaveRing: 'either' };
        const start = createInitialGameState(
          'game',
          'square8',
          base.players,
          base.timeControl,
          false,
          1,
          rules
        );
        start.gameStatus = 'active';
        start.currentPhase = 'movement';
        for (const player of start.players) player.ringsInHand -= 1;
        start.board.stacks.set('0,0', {
          position: { x: 0, y: 0 },
          rings: [1, 2],
          stackHeight: 2,
          capHeight: 1,
          controllingPlayer: 1,
        });
        const step = getValidMoves(start).find(
          (m) =>
            m.type === 'move_stack' &&
            m.to.x === 4 &&
            m.to.y === 0 &&
            (choice === 'joined'
              ? m.direction?.x === -1
              : m.leaves === (choice === 'standard' ? undefined : choice))
        );
        if (!step) throw new Error('Expected a legal step');
        const state = { ...processTurn(start, step).nextState, moveHistory: [step] };
        expect(state.board.stacks.get('4,0')?.rings).toEqual(
          choice === 'top' ? [2] : choice === 'bottom' ? [1] : [1, 2]
        );
        const expected = moveMatchKey(step);
        const time = step.timestamp.getTime();
        const saved = serializeGameState(state);
        const resumed = deserializeGameState(saved);
        const again = deserializeGameState(saved);

        // Editing one branch must not redirect the recorded move in its siblings.
        const edit = (move: Move) => {
          move.to.x = 3;
          if (move.direction) move.direction.x = 1;
          move.timestamp.setTime(0);
        };
        edit(resumed.moveHistory[0]);
        expect(moveMatchKey(saved.moveHistory[0])).toBe(expected);
        expect(moveMatchKey(again.moveHistory[0])).toBe(expected);
        expect(saved.moveHistory[0].timestamp.getTime()).toBe(time);
        edit(saved.moveHistory[0]);
        expect(moveMatchKey(step)).toBe(expected);
        expect(step.timestamp.getTime()).toBe(time);
      }
    );

    it('keeps exported move targets and timestamps separate from the game', () => {
      const game = createGameStateWithMoves();
      const saved = serializeGameState(game);
      saved.moveHistory[0].to.x = 6;
      saved.moveHistory[0].timestamp.setTime(0);
      expect(game.moveHistory[0].to).toEqual({ x: 3, y: 3 });
      expect(game.moveHistory[0].timestamp.toISOString()).toBe('2024-01-01T10:00:00.000Z');
    });

    it('isolates the line positions and direction during export and restore', () => {
      const board = createPopulatedBoardState();
      const saved = serializeBoardState(board);
      board.formedLines[0].positions[0].x = 4;
      board.formedLines[0].direction.x = -1;
      const first = deserializeBoardState(saved);
      expect(first.formedLines).toEqual(createPopulatedBoardState().formedLines);
      first.formedLines[0].positions.reverse();
      first.formedLines[0].direction.y = 1;
      expect(deserializeBoardState(saved).formedLines).toEqual(
        createPopulatedBoardState().formedLines
      );
    });
  });

  describe('serializeBoardState', () => {
    it('should serialize an empty board state', () => {
      const board = createMinimalBoardState();
      const serialized = serializeBoardState(board);

      expect(serialized.type).toBe('square8');
      expect(serialized.size).toBe(8);
      expect(Object.keys(serialized.stacks)).toHaveLength(0);
      expect(Object.keys(serialized.markers)).toHaveLength(0);
      expect(Object.keys(serialized.collapsedSpaces)).toHaveLength(0);
    });

    it('should serialize stacks correctly', () => {
      const board = createPopulatedBoardState();
      const serialized = serializeBoardState(board);

      expect(Object.keys(serialized.stacks)).toHaveLength(2);
      expect(serialized.stacks['3,3']).toEqual({
        position: { x: 3, y: 3 },
        rings: [1, 2, 1],
        stackHeight: 3,
        capHeight: 1,
        controllingPlayer: 1,
      });
      expect(serialized.stacks['4,4'].controllingPlayer).toBe(2);
    });

    it('should serialize markers correctly', () => {
      const board = createPopulatedBoardState();
      const serialized = serializeBoardState(board);

      expect(Object.keys(serialized.markers)).toHaveLength(2);
      expect(serialized.markers['5,5']).toEqual({
        position: { x: 5, y: 5 },
        player: 1,
        type: 'regular',
      });
      expect(serialized.markers['6,6'].type).toBe('collapsed');
    });

    it('should serialize collapsedSpaces correctly', () => {
      const board = createPopulatedBoardState();
      const serialized = serializeBoardState(board);

      expect(Object.keys(serialized.collapsedSpaces)).toHaveLength(1);
      expect(serialized.collapsedSpaces['7,7']).toBe(1);
    });

    it('should serialize eliminatedRings correctly', () => {
      const board = createPopulatedBoardState();
      const serialized = serializeBoardState(board);

      expect(serialized.eliminatedRings).toEqual({ 1: 2, 2: 3 });
    });

    it('should serialize formedLines correctly', () => {
      const board = createPopulatedBoardState();
      const serialized = serializeBoardState(board);

      expect(serialized.formedLines).toHaveLength(1);
    });

    it('should handle board with no formedLines', () => {
      const board = createMinimalBoardState();
      delete (board as { formedLines?: unknown[] }).formedLines;
      const serialized = serializeBoardState(board);

      expect(serialized.formedLines).toEqual([]);
    });
  });

  describe('deserializeBoardState', () => {
    it('should deserialize an empty board state', () => {
      const serialized = {
        type: 'square8',
        size: 8,
        stacks: {},
        markers: {},
        collapsedSpaces: {},
        eliminatedRings: { 1: 0, 2: 0 },
      };

      const board = deserializeBoardState(serialized);

      expect(board.type).toBe('square8');
      expect(board.size).toBe(8);
      expect(board.stacks.size).toBe(0);
      expect(board.markers.size).toBe(0);
      expect(board.collapsedSpaces.size).toBe(0);
      expect(board.territories.size).toBe(0);
    });

    it('should deserialize stacks correctly', () => {
      const serialized = {
        type: 'square8',
        size: 8,
        stacks: {
          '3,3': {
            position: { x: 3, y: 3 },
            rings: [1, 2, 1],
            stackHeight: 3,
            capHeight: 1,
            controllingPlayer: 1,
          },
        },
        markers: {},
        collapsedSpaces: {},
        eliminatedRings: {},
      };

      const board = deserializeBoardState(serialized);

      expect(board.stacks.size).toBe(1);
      const stack = board.stacks.get('3,3');
      expect(stack?.rings).toEqual([1, 2, 1]);
      expect(stack?.controllingPlayer).toBe(1);
    });

    it('should deserialize markers correctly', () => {
      const serialized = {
        type: 'square8',
        size: 8,
        stacks: {},
        markers: {
          '5,5': {
            position: { x: 5, y: 5 },
            player: 1,
            type: 'regular',
          },
        },
        collapsedSpaces: {},
        eliminatedRings: {},
      };

      const board = deserializeBoardState(serialized);

      expect(board.markers.size).toBe(1);
      const marker = board.markers.get('5,5');
      expect(marker?.player).toBe(1);
      expect(marker?.type).toBe('regular');
    });

    it('should deserialize collapsedSpaces correctly', () => {
      const serialized = {
        type: 'square8',
        size: 8,
        stacks: {},
        markers: {},
        collapsedSpaces: { '7,7': 1 },
        eliminatedRings: {},
      };

      const board = deserializeBoardState(serialized);

      expect(board.collapsedSpaces.size).toBe(1);
      expect(board.collapsedSpaces.get('7,7')).toBe(1);
    });

    it('should handle missing formedLines', () => {
      const serialized = {
        type: 'square8',
        size: 8,
        stacks: {},
        markers: {},
        collapsedSpaces: {},
        eliminatedRings: {},
        // formedLines is missing
      };

      const board = deserializeBoardState(serialized);

      expect(board.formedLines).toEqual([]);
    });

    it('should deserialize formedLines when present', () => {
      const serialized = {
        type: 'square8',
        size: 8,
        stacks: {},
        markers: {},
        collapsedSpaces: {},
        eliminatedRings: {},
        formedLines: [{ player: 1, length: 4 }],
      };

      const board = deserializeBoardState(serialized);

      expect(board.formedLines).toHaveLength(1);
    });
  });

  describe('serializeGameState', () => {
    it('should serialize a minimal game state', () => {
      const state = createMinimalGameState();
      const serialized = serializeGameState(state);

      expect(serialized.gameId).toBe('game-123');
      expect(serialized.currentPlayer).toBe(1);
      expect(serialized.currentPhase).toBe('ring_placement');
      expect(serialized.gameStatus).toBe('active');
      expect(serialized.victoryThreshold).toBe(18);
      expect(serialized.territoryVictoryThreshold).toBe(33);
    });

    it('keeps the winner of a finished game through a round trip', () => {
      const state = createMinimalGameState();
      expect(serializeGameState(state).winner).toBeUndefined();

      state.gameStatus = 'completed';
      state.winner = 2;
      const serialized = serializeGameState(state);
      expect(serialized.winner).toBe(2);
      expect(deserializeGameState(serialized).winner).toBe(2);
      expect(jsonToGameState(gameStateToJson(state)).winner).toBe(2);
    });

    it('should calculate turnNumber from moveHistory length', () => {
      const state = createMinimalGameState();
      state.moveHistory = [];
      let serialized = serializeGameState(state);
      expect(serialized.turnNumber).toBe(1);

      state.moveHistory = [{ id: 'm1' } as Move, { id: 'm2' } as Move];
      serialized = serializeGameState(state);
      expect(serialized.turnNumber).toBe(3);
    });

    it('should serialize players correctly', () => {
      const state = createMinimalGameState();
      const serialized = serializeGameState(state);

      expect(serialized.players).toHaveLength(2);
      expect(serialized.players[0]).toEqual({
        playerNumber: 1,
        ringsInHand: 18,
        eliminatedRings: 0,
        territorySpaces: 0,
        isActive: true,
      });
    });

    it('should serialize moveHistory with content', () => {
      const state = createGameStateWithMoves();
      const serialized = serializeGameState(state);

      expect(serialized.moveHistory).toHaveLength(2);
      expect(serialized.moveHistory[0].id).toBe('move-1');
      expect(serialized.moveHistory[1].id).toBe('move-2');
    });

    it('should include totalRingsEliminated', () => {
      const state = createGameStateWithMoves();
      const serialized = serializeGameState(state);

      expect(serialized.totalRingsEliminated).toBe(5);
    });

    it('should preserve canonical counters and metadata', () => {
      const state = createMinimalGameState();
      const serialized = serializeGameState(state);

      expect(serialized.totalRingsInPlay).toBe(36);
      expect(serialized.territoryVictoryMinimum).toBe(33);
      expect(serialized.lpsRoundsRequired).toBe(3);
    });

    it('should include chainCapturePosition when present', () => {
      const state = createMinimalGameState();
      state.chainCapturePosition = { x: 5, y: 5 };
      const serialized = serializeGameState(state);

      expect(serialized.chainCapturePosition).toEqual({ x: 5, y: 5 });
    });

    it('should not include chainCapturePosition when absent', () => {
      const state = createMinimalGameState();
      state.chainCapturePosition = undefined;
      const serialized = serializeGameState(state);

      expect(serialized.chainCapturePosition).toBeUndefined();
    });

    it('should handle empty moveHistory', () => {
      const state = createMinimalGameState();
      state.moveHistory = [];
      const serialized = serializeGameState(state);

      expect(serialized.turnNumber).toBe(1);
      expect(serialized.moveHistory).toEqual([]);
    });
  });

  describe('deserializeGameState', () => {
    it('should deserialize a minimal serialized state', () => {
      const serialized = {
        gameId: 'game-456',
        board: {
          type: 'square8',
          size: 8,
          stacks: {},
          markers: {},
          collapsedSpaces: {},
          eliminatedRings: {},
        },
        players: [
          { playerNumber: 1, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
          { playerNumber: 2, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
        ],
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        turnNumber: 1,
        moveHistory: [],
        gameStatus: 'active',
        victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
        territoryVictoryThreshold: 33,
      };

      const state = deserializeGameState(serialized);

      expect(state.id).toBe('game-456');
      expect(state.boardType).toBe('square8');
      expect(state.currentPlayer).toBe(1);
      expect(state.currentPhase).toBe('ring_placement');
      expect(state.gameStatus).toBe('active');
    });

    it('should handle missing gameId', () => {
      const serialized = {
        board: {
          type: 'square8',
          size: 8,
          stacks: {},
          markers: {},
          collapsedSpaces: {},
          eliminatedRings: {},
        },
        players: [
          { playerNumber: 1, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
          { playerNumber: 2, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
        ],
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        turnNumber: 1,
        moveHistory: [],
        gameStatus: 'active',
        victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
        territoryVictoryThreshold: 33,
      };

      const state = deserializeGameState(serialized);

      expect(state.id).toBe('');
    });

    it('should deserialize players with isActive flag', () => {
      const serialized = {
        board: {
          type: 'square8',
          size: 8,
          stacks: {},
          markers: {},
          collapsedSpaces: {},
          eliminatedRings: {},
        },
        players: [
          {
            playerNumber: 1,
            ringsInHand: 18,
            eliminatedRings: 0,
            territorySpaces: 0,
            isActive: true,
          },
          {
            playerNumber: 2,
            ringsInHand: 18,
            eliminatedRings: 0,
            territorySpaces: 0,
            isActive: false,
          },
        ],
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        turnNumber: 1,
        moveHistory: [],
        gameStatus: 'active',
        victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
        territoryVictoryThreshold: 33,
      };

      const state = deserializeGameState(serialized);

      expect(state.players[0].type).toBe('human'); // isActive: true -> 'human'
      expect(state.players[1].type).toBe('ai'); // isActive: false -> 'ai'
    });

    it('should deserialize moveHistory correctly', () => {
      const serialized = {
        board: {
          type: 'square8',
          size: 8,
          stacks: {},
          markers: {},
          collapsedSpaces: {},
          eliminatedRings: {},
        },
        players: [
          { playerNumber: 1, ringsInHand: 17, eliminatedRings: 0, territorySpaces: 0 },
          { playerNumber: 2, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
        ],
        currentPlayer: 2,
        currentPhase: 'ring_placement',
        turnNumber: 2,
        moveHistory: [
          {
            id: 'move-1',
            type: 'place_ring',
            player: 1,
            to: { x: 3, y: 3 },
            timestamp: '2024-01-01T10:00:00Z',
            thinkTime: 1500,
            moveNumber: 1,
          },
        ],
        gameStatus: 'active',
        victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
        territoryVictoryThreshold: 33,
      };

      const state = jsonToGameState(JSON.stringify(serialized));

      expect(state.moveHistory).toHaveLength(1);
      expect(state.moveHistory[0].id).toBe('move-1');
      expect(state.moveHistory[0].timestamp).toBeInstanceOf(Date);
      expect(state.moveHistory[0].timestamp.toISOString()).toBe('2024-01-01T10:00:00.000Z');
    });

    it('should handle missing totalRingsEliminated', () => {
      const serialized = {
        board: {
          type: 'square8',
          size: 8,
          stacks: {},
          markers: {},
          collapsedSpaces: {},
          eliminatedRings: {},
        },
        players: [
          { playerNumber: 1, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
          { playerNumber: 2, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
        ],
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        turnNumber: 1,
        moveHistory: [],
        gameStatus: 'active',
        victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
        territoryVictoryThreshold: 33,
      };

      const state = deserializeGameState(serialized);

      expect(state.totalRingsEliminated).toBe(0);
    });

    it('should infer totalRingsInPlay from rings in hand plus rings on board when omitted', () => {
      const serialized = {
        board: {
          type: 'square8',
          size: 8,
          stacks: {
            '3,3': {
              position: { x: 3, y: 3 },
              rings: [1, 2, 1],
              stackHeight: 3,
              capHeight: 1,
              controllingPlayer: 1,
            },
          },
          markers: {},
          collapsedSpaces: {},
          eliminatedRings: {},
        },
        players: [
          { playerNumber: 1, ringsInHand: 10, eliminatedRings: 0, territorySpaces: 0 },
          { playerNumber: 2, ringsInHand: 9, eliminatedRings: 0, territorySpaces: 0 },
        ],
        currentPlayer: 1,
        currentPhase: 'movement',
        turnNumber: 1,
        moveHistory: [],
        gameStatus: 'active',
        victoryThreshold: 18,
        territoryVictoryThreshold: 33,
      };

      const state = deserializeGameState(serialized);

      expect(state.totalRingsInPlay).toBe(22);
    });

    it('should deserialize territoryVictoryMinimum and lpsRoundsRequired when present', () => {
      const serialized = {
        board: {
          type: 'square8',
          size: 8,
          stacks: {},
          markers: {},
          collapsedSpaces: {},
          eliminatedRings: {},
        },
        players: [
          { playerNumber: 1, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
          { playerNumber: 2, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
        ],
        currentPlayer: 1,
        currentPhase: 'ring_placement',
        turnNumber: 1,
        moveHistory: [],
        gameStatus: 'active',
        victoryThreshold: 18,
        territoryVictoryThreshold: 33,
        territoryVictoryMinimum: 33,
        lpsRoundsRequired: 4,
      };

      const state = deserializeGameState(serialized);

      expect(state.territoryVictoryMinimum).toBe(33);
      expect(state.lpsRoundsRequired).toBe(4);
    });

    it('should include chainCapturePosition when present', () => {
      const serialized = {
        board: {
          type: 'square8',
          size: 8,
          stacks: {},
          markers: {},
          collapsedSpaces: {},
          eliminatedRings: {},
        },
        players: [
          { playerNumber: 1, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
          { playerNumber: 2, ringsInHand: 18, eliminatedRings: 0, territorySpaces: 0 },
        ],
        currentPlayer: 1,
        currentPhase: 'chain_capture',
        chainCapturePosition: { x: 4, y: 4 },
        turnNumber: 5,
        moveHistory: [],
        gameStatus: 'active',
        victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
        territoryVictoryThreshold: 33,
      };

      const state = deserializeGameState(serialized);

      expect(state.chainCapturePosition).toEqual({ x: 4, y: 4 });
    });
  });

  describe('gameStateToJson', () => {
    it('should convert game state to JSON string', () => {
      const state = createMinimalGameState();
      const json = gameStateToJson(state);

      expect(typeof json).toBe('string');
      const parsed = JSON.parse(json);
      expect(parsed.gameId).toBe('game-123');
      expect(parsed.currentPlayer).toBe(1);
    });

    it('should produce formatted JSON', () => {
      const state = createMinimalGameState();
      const json = gameStateToJson(state);

      // Should have newlines (formatted with indent 2)
      expect(json).toContain('\n');
    });

    it('should handle complex game states', () => {
      const state = createGameStateWithMoves();
      const json = gameStateToJson(state);

      const parsed = JSON.parse(json);
      expect(parsed.moveHistory).toHaveLength(2);
      expect(Object.keys(parsed.board.stacks)).toHaveLength(2);
    });
  });

  describe('jsonToGameState', () => {
    it('should convert JSON string to game state', () => {
      const json = `{
        "gameId": "game-789",
        "board": {
          "type": "square8",
          "size": 8,
          "stacks": {},
          "markers": {},
          "collapsedSpaces": {},
          "eliminatedRings": {}
        },
        "players": [
          { "playerNumber": 1, "ringsInHand": 18, "eliminatedRings": 0, "territorySpaces": 0 },
          { "playerNumber": 2, "ringsInHand": 18, "eliminatedRings": 0, "territorySpaces": 0 }
        ],
        "currentPlayer": 1,
        "currentPhase": "ring_placement",
        "turnNumber": 1,
        "moveHistory": [],
        "gameStatus": "active",
        "victoryThreshold": 18,
        "territoryVictoryThreshold": 33
      }`;

      const state = jsonToGameState(json);

      expect(state.id).toBe('game-789');
      expect(state.currentPlayer).toBe(1);
      expect(state.board.stacks.size).toBe(0);
    });

    it('should roundtrip correctly', () => {
      const originalState = createGameStateWithMoves();
      const json = gameStateToJson(originalState);
      const restoredState = jsonToGameState(json);

      expect(restoredState.id).toBe(originalState.id);
      expect(restoredState.currentPlayer).toBe(originalState.currentPlayer);
      expect(restoredState.moveHistory.length).toBe(originalState.moveHistory.length);
    });
  });

  describe('createTestVector', () => {
    it('should create a test vector with all required fields', () => {
      const state = createMinimalGameState();
      const move: Move = {
        id: 'test-move',
        type: 'place_ring',
        player: 1,
        to: { x: 3, y: 3 },
        timestamp: new Date(),
        thinkTime: 1000,
        moveNumber: 1,
      };
      const assertions = {
        currentPlayerChanged: true,
        newCurrentPlayer: 2,
      };

      const vector = createTestVector(
        'test-001',
        'placement',
        'Test ring placement',
        state,
        move,
        assertions
      );

      expect(vector).toMatchObject({
        id: 'test-001',
        category: 'placement',
        description: 'Test ring placement',
        input: {
          move: move,
        },
        expectedOutput: {
          status: 'complete',
          assertions: assertions,
        },
        tags: [],
        source: 'generated',
      });
      expect((vector as { createdAt: string }).createdAt).toBeDefined();
    });

    it('should serialize the input state', () => {
      const state = createMinimalGameState();
      const move: Move = {
        id: 'test-move',
        type: 'place_ring',
        player: 1,
        to: { x: 3, y: 3 },
        timestamp: new Date(),
        thinkTime: 1000,
        moveNumber: 1,
      };

      const vector = createTestVector('test-002', 'test', 'Test', state, move, {});

      const input = (vector as { input: { state: { gameId: string } } }).input;
      expect(input.state.gameId).toBe('game-123');
    });
  });

  describe('computeStateDiff', () => {
    it('should detect currentPlayer change', () => {
      const before = createMinimalGameState();
      const after = { ...createMinimalGameState(), currentPlayer: 2 };

      const diff = computeStateDiff(before, after);

      expect(diff.currentPlayerChanged).toBe(true);
      expect(diff.newCurrentPlayer).toBe(2);
    });

    it('should not include currentPlayerChanged when unchanged', () => {
      const before = createMinimalGameState();
      const after = createMinimalGameState();

      const diff = computeStateDiff(before, after);

      expect(diff.currentPlayerChanged).toBeUndefined();
    });

    it('should detect currentPhase change', () => {
      const before = createMinimalGameState();
      const after = { ...createMinimalGameState(), currentPhase: 'movement' as const };

      const diff = computeStateDiff(before, after);

      expect(diff.currentPhaseChanged).toBe(true);
      expect(diff.newCurrentPhase).toBe('movement');
    });

    it('should detect gameStatus change', () => {
      const before = createMinimalGameState();
      const after = { ...createMinimalGameState(), gameStatus: 'finished' as const };

      const diff = computeStateDiff(before, after);

      expect(diff.gameStatusChanged).toBe(true);
      expect(diff.newGameStatus).toBe('finished');
    });

    it('should calculate stack count delta', () => {
      const before = createMinimalGameState();
      const after = createMinimalGameState();
      after.board.stacks.set('3,3', {
        position: { x: 3, y: 3 },
        rings: [1],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 1,
      });

      const diff = computeStateDiff(before, after);

      expect(diff.stackCountDelta).toBe(1);
    });

    it('should calculate marker count delta', () => {
      const before = createMinimalGameState();
      before.board.markers.set('1,1', {
        position: { x: 1, y: 1 },
        player: 1,
        type: 'regular',
      });
      const after = createMinimalGameState();

      const diff = computeStateDiff(before, after);

      expect(diff.markerCountDelta).toBe(-1);
    });

    it('should calculate collapsed count delta', () => {
      const before = createMinimalGameState();
      const after = createMinimalGameState();
      after.board.collapsedSpaces.set('5,5', 1);
      after.board.collapsedSpaces.set('6,6', 2);

      const diff = computeStateDiff(before, after);

      expect(diff.collapsedCountDelta).toBe(2);
    });

    it('should calculate S-invariant delta', () => {
      const before = createMinimalGameState();
      const after = createMinimalGameState();
      // Add a stack to change S-invariant
      after.board.stacks.set('3,3', {
        position: { x: 3, y: 3 },
        rings: [1],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 1,
      });

      const diff = computeStateDiff(before, after);

      expect(typeof diff.sInvariantDelta).toBe('number');
    });

    it('should handle multiple changes at once', () => {
      const before = createMinimalGameState();
      const after = createGameStateWithMoves();
      after.currentPlayer = 2;
      after.currentPhase = 'movement';
      after.gameStatus = 'active';

      const diff = computeStateDiff(before, after);

      expect(diff.currentPlayerChanged).toBe(true);
      expect(diff.currentPhaseChanged).toBe(true);
      expect(diff.stackCountDelta).toBe(2); // createPopulatedBoardState adds 2 stacks
    });
  });

  describe('roundtrip integrity', () => {
    it('should preserve board state through serialize/deserialize', () => {
      const original = createPopulatedBoardState();
      const serialized = serializeBoardState(original);
      const deserialized = deserializeBoardState(serialized);

      expect(deserialized.type).toBe(original.type);
      expect(deserialized.size).toBe(original.size);
      expect(deserialized.stacks.size).toBe(original.stacks.size);
      expect(deserialized.markers.size).toBe(original.markers.size);
      expect(deserialized.collapsedSpaces.size).toBe(original.collapsedSpaces.size);
    });

    it('should preserve game state through serialize/deserialize', () => {
      const original = createGameStateWithMoves();
      const serialized = serializeGameState(original);
      const deserialized = deserializeGameState(serialized);

      expect(deserialized.id).toBe(original.id);
      expect(deserialized.currentPlayer).toBe(original.currentPlayer);
      expect(deserialized.currentPhase).toBe(original.currentPhase);
      expect(deserialized.gameStatus).toBe(original.gameStatus);
      expect(deserialized.moveHistory.length).toBe(original.moveHistory.length);
    });
  });
});
