/** @jest-environment jsdom */
import { saveCustomScenario } from '../../../src/client/sandbox/scenarioLoader';
import { deserializeGameState } from '../../../src/shared/engine/contracts/serialization';
import { validateSerializedGameState } from '../../../src/shared/engine/contracts/validators';
import { BoardStateSchema } from '../../../src/shared/engine/contracts/schemas';
import { BOARD_CONFIGS } from '../../../src/shared/types/game';
/**
 * statePersistence.branchCoverage.test.ts
 *
 * Branch coverage tests for statePersistence.ts
 */

import {
  saveCurrentGameState,
  exportScenarioToFile,
  exportGameStateToFile,
  buildTestFixtureFromGameState,
  importScenarioFromFile,
  importAndSaveScenarioFromFile,
} from '../../../src/client/sandbox/statePersistence';
import type { GameState, BoardState, Player } from '../../../src/shared/types/game';

// Mock dependencies
jest.mock('../../../src/client/sandbox/scenarioLoader', () => ({
  saveCustomScenario: jest.fn(),
}));

// Helper to create game states for testing
function createGameState(overrides: Partial<GameState> = {}): GameState {
  const defaultPlayers: Player[] = [
    {
      id: 'p1',
      username: 'Player1',
      playerNumber: 1,
      type: 'human',
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'p2',
      username: 'Player2',
      playerNumber: 2,
      type: 'human',
      isReady: true,
      timeRemaining: 600000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];

  const defaultBoard: BoardState = {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: {},
    size: 8,
    type: 'square8',
  };

  return {
    id: 'test-game',
    boardType: 'square8',
    board: defaultBoard,
    players: defaultPlayers,
    currentPhase: 'ring_placement',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: 2,
    totalRingsInPlay: 36,
    totalRingsEliminated: 0,
    victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
    territoryVictoryThreshold: 33,
    ...overrides,
  } as GameState;
}

describe('statePersistence', () => {
  beforeEach(() => {
    jest.clearAllMocks();
  });

  describe('saveCurrentGameState', () => {
    it('saves game state with provided metadata', () => {
      const gameState = createGameState();
      const result = saveCurrentGameState(gameState, {
        name: 'My Test Game',
        description: 'Test description',
        category: 'custom',
        tags: ['test', 'custom'],
      });

      expect(result.name).toBe('My Test Game');
      expect(result.description).toBe('Test description');
      expect(result.category).toBe('custom');
      expect(result.tags).toEqual(['test', 'custom']);
      expect(result.id).toMatch(/^custom_\d+_[a-z0-9]+$/);
    });

    it('uses default name when not provided', () => {
      const gameState = createGameState();
      const result = saveCurrentGameState(gameState, { name: '' });

      expect(result.name).toContain('Saved Game');
    });

    it('keeps the same player after placement and counts only the recorded move', () => {
      const gameState = createGameState({
        moveHistory: [
          {
            id: '1',
            type: 'place_ring',
            player: 1,
            to: { x: 0, y: 0 },
            timestamp: new Date(),
            thinkTime: 0,
            moveNumber: 1,
          },
        ],
        currentPhase: 'movement',
      });
      const result = saveCurrentGameState(gameState, { name: 'Test' });

      expect(result.description).toBe('Move 1 · Player 1 · Movement');
    });

    it('counts automatic steps in the saved index without calling each a turn', () => {
      const gameState = createGameState({
        currentPlayer: 2,
        moveHistory: (
          ['place_ring', 'move_stack', 'no_line_action', 'no_territory_action'] as const
        ).map((type, i) => ({
          id: String(i),
          type,
          player: 1,
          to: { x: 0, y: 1 },
          timestamp: new Date(),
          thinkTime: 0,
          moveNumber: i + 1,
        })),
      });
      const save = () => saveCurrentGameState(gameState, { name: 'Test' });
      expect(save().description).toBe('Move 4 · Player 2 · Ring placement');
      // A clock can end the game without a terminal move or another phase change.
      gameState.gameStatus = 'completed';
      expect(save().description).toBe('Move 4 · Game over');
    });

    it('infers category from ring_placement phase', () => {
      const gameState = createGameState({ currentPhase: 'ring_placement' });
      const result = saveCurrentGameState(gameState, { name: 'Test' });

      expect(result.category).toBe('placement');
    });

    it('infers category from movement phase', () => {
      const gameState = createGameState({ currentPhase: 'movement' });
      const result = saveCurrentGameState(gameState, { name: 'Test' });

      expect(result.category).toBe('movement');
    });

    it('infers category from chain_capture phase', () => {
      const gameState = createGameState({ currentPhase: 'chain_capture' });
      const result = saveCurrentGameState(gameState, { name: 'Test' });

      expect(result.category).toBe('chain_capture');
    });

    it('infers category from process_line phase', () => {
      const gameState = createGameState({ currentPhase: 'process_line' });
      const result = saveCurrentGameState(gameState, { name: 'Test' });

      expect(result.category).toBe('line_processing');
    });

    it('infers category from choose_line_option phase', () => {
      const gameState = createGameState({ currentPhase: 'choose_line_option' });
      const result = saveCurrentGameState(gameState, { name: 'Test' });

      expect(result.category).toBe('line_processing');
    });

    it('infers category from choose_territory_option phase', () => {
      const gameState = createGameState({ currentPhase: 'choose_territory_option' });
      const result = saveCurrentGameState(gameState, { name: 'Test' });

      expect(result.category).toBe('territory_processing');
    });

    it('defaults to custom category for unknown phases', () => {
      const gameState = createGameState({
        currentPhase: 'unknown_phase' as GameState['currentPhase'],
      });
      const result = saveCurrentGameState(gameState, { name: 'Test' });

      expect(result.category).toBe('custom');
    });

    it('generates default tags from phase', () => {
      const gameState = createGameState({ currentPhase: 'movement' });
      const result = saveCurrentGameState(gameState, { name: 'Test' });

      expect(result.tags).toContain('saved');
      expect(result.tags).toContain('movement');
    });
  });

  describe('buildTestFixtureFromGameState', () => {
    it('creates fixture with all required fields', () => {
      const gameState = createGameState({
        currentPhase: 'movement',
        currentPlayer: 2,
        moveHistory: [
          {
            id: '1',
            type: 'place_ring',
            player: 1,
            to: { x: 0, y: 0 },
            timestamp: new Date(),
            thinkTime: 0,
            moveNumber: 1,
          },
        ],
        history: [{ action: {}, before: {}, after: {} }] as GameState['history'],
      });
      (gameState as GameState & { rngSeed: number }).rngSeed = 12345;

      const fixture = buildTestFixtureFromGameState(gameState) as {
        kind: string;
        boardType: string;
        currentPhase: string;
        currentPlayer: number;
        rngSeed: number;
        moveHistory: unknown[];
        historyLength: number;
        debug: {
          gameStatus: string;
          perPlayerActions: Array<{
            playerNumber: number;
            summary: {
              hasTurnMaterial: boolean;
              hasGlobalPlacementAction: boolean;
              hasPhaseLocalInteractiveMove: boolean;
              hasForcedEliminationAction: boolean;
            };
          }>;
          isANMState: boolean;
          victoryProbe: { isGameOver: boolean; winner?: number; reason?: string | undefined };
        };
      };

      expect(fixture.kind).toBe('ringrift_sandbox_fixture_v1');
      expect(fixture.boardType).toBe('square8');
      expect(fixture.currentPhase).toBe('movement');
      expect(fixture.currentPlayer).toBe(2);
      expect(fixture.rngSeed).toBe(12345);
      expect(fixture.moveHistory).toHaveLength(1);
      expect(fixture.historyLength).toBe(1);
      expect(fixture.debug.gameStatus).toBe(gameState.gameStatus);
      expect(fixture.debug.perPlayerActions).toHaveLength(gameState.players.length);
    });

    it('handles null rngSeed', () => {
      const gameState = createGameState();
      // Ensure rngSeed is not set
      delete (gameState as GameState & { rngSeed?: number }).rngSeed;

      const fixture = buildTestFixtureFromGameState(gameState) as { rngSeed: number | null };

      expect(fixture.rngSeed).toBeNull();
    });

    it('handles undefined moveHistory', () => {
      const gameState = createGameState();
      // @ts-expect-error - Testing undefined case
      gameState.moveHistory = undefined;

      const fixture = buildTestFixtureFromGameState(gameState) as { moveHistory: unknown[] };

      expect(fixture.moveHistory).toEqual([]);
    });

    it('handles undefined history', () => {
      const gameState = createGameState();
      // @ts-expect-error - Testing undefined case
      gameState.history = undefined;

      const fixture = buildTestFixtureFromGameState(gameState) as { historyLength: number };

      expect(fixture.historyLength).toBe(0);
    });
  });

  const asFile = (data: unknown) => ({ text: async () => JSON.stringify(data) }) as File;
  const scenario = () => saveCurrentGameState(createGameState(), { name: 'One + two!' });

  it.each(['scenario', 'game'])(
    'downloads an actual %s as JSON and releases the URL',
    async (kind) => {
      const original = scenario();
      const create = jest.fn((_blob: Blob) => 'blob:local');
      const revoke = jest.fn();
      const oldCreate = URL.createObjectURL,
        oldRevoke = URL.revokeObjectURL;
      URL.createObjectURL = create;
      URL.revokeObjectURL = revoke;
      const click = jest.spyOn(HTMLAnchorElement.prototype, 'click').mockImplementation(() => {});
      try {
        if (kind === 'game') exportGameStateToFile(createGameState(), original.name);
        else exportScenarioToFile(original);
        const anchor = click.mock.instances[0] as unknown as HTMLAnchorElement;
        expect(anchor.download).toEqual('ringrift_scenario_one_two.json');
        expect(anchor.isConnected).toBe(false);
        expect(revoke).toHaveBeenCalledWith('blob:local');
        const blob = create.mock.calls[0][0];
        const json = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result));
          reader.onerror = reject;
          reader.readAsText(blob);
        });
        expect(await importScenarioFromFile({ text: async () => json } as File)).toMatchObject({
          name: original.name,
          state: original.state,
        });
      } finally {
        click.mockRestore();
        URL.createObjectURL = oldCreate;
        URL.revokeObjectURL = oldRevoke;
      }
    }
  );

  it.each(Object.keys(BOARD_CONFIGS) as GameState['boardType'][])(
    'accepts a complete %s position without discarding constraints',
    async (boardType) => {
      const state = createGameState({
        boardType,
        currentPhase: 'movement',
        mustMoveFromStackKey: '0,0',
        rngSeed: 73,
        lpsRoundsRequired: 4,
        territoryVictoryMinimum: 4,
        rulesOptions: { swapRuleEnabled: true, lpsRoundsRequired: 4 },
      });
      state.board.type = boardType;
      state.board.size = BOARD_CONFIGS[boardType].size;
      const position = boardType.startsWith('hex') ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
      state.mustMoveFromStackKey = Object.values(position).join(',');
      state.players[0].ringsInHand--;
      state.board.stacks.set(state.mustMoveFromStackKey, {
        position,
        rings: [1],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 1,
      });
      state.moveHistory = [
        {
          id: '1',
          moveNumber: 1,
          type: 'place_ring',
          player: 1,
          to: position,
          placementCount: 1,
          thinkTime: 0,
          timestamp: new Date(0),
        },
      ];
      const wire = saveCurrentGameState(state, { name: 'board' }).state;
      const result = validateSerializedGameState(JSON.parse(JSON.stringify(wire)));
      expect(result.success).toBe(true);
      expect(BoardStateSchema.properties.type.enum).toContain(boardType);
      if (!result.success) throw new Error(result.error);
      expect(result.data).toMatchObject({
        mustMoveFromStackKey: state.mustMoveFromStackKey,
        rulesOptions: state.rulesOptions,
        rngSeed: 73,
        totalRingsInPlay: 36,
        lpsRoundsRequired: 4,
        territoryVictoryMinimum: 4,
      });
      const saved = await importAndSaveScenarioFromFile(
        asFile({ ...scenario(), boardType, state: wire })
      );
      const restored = deserializeGameState(saved.state);
      expect(restored.rngSeed).toBe(73);
      expect(restored.moveHistory[0].timestamp).toEqual(new Date(0));
      expect(saveCustomScenario).toHaveBeenLastCalledWith(saved);
    }
  );

  it.each([[], [0], [0, 0, 36]].map((points) => ({ points })))(
    'rejects multiplier totals $points that do not match the seats before saving',
    async ({ points }) => {
      const data = scenario();
      const state = {
        ...data.state,
        rulesOptions: { scoring: 'multiplier' },
        turnPoints: { points, ringsAtTurnStart: 0 },
      };
      jest.mocked(saveCustomScenario).mockClear();
      await expect(importAndSaveScenarioFromFile(asFile({ ...data, state }))).rejects.toThrow(
        /points/i
      );
      await expect(
        importScenarioFromFile(asFile({ kind: 'ringrift_sandbox_fixture_v1', state }))
      ).rejects.toThrow(/points/i);
      expect(saveCustomScenario).not.toHaveBeenCalled();
    }
  );

  it('preserves one multiplier total per seat including zero', async () => {
    const data = scenario();
    const turnPoints = { points: [0, 17], ringsAtTurnStart: 0 };
    const state = { ...data.state, rulesOptions: { scoring: 'multiplier' }, turnPoints };
    const imported = await importScenarioFromFile(asFile({ ...data, state }));
    expect(imported.state).toMatchObject({ turnPoints });
  });

  describe('multiplier turn on import', () => {
    function secondSeat(currentPhase: string, ringsAtTurnStart: number) {
      const data = scenario();
      data.state.players[0].eliminatedRings = 5;
      data.state.players[1].eliminatedRings = 2;
      return {
        ...data,
        state: {
          ...data.state,
          currentPlayer: 2,
          currentPhase,
          rulesOptions: { scoring: 'multiplier' },
          turnPoints: { points: [10, 4], ringsAtTurnStart },
        },
      };
    }

    it.each([
      ['movement', 5],
      ['territory_processing', 3],
      ['ring_placement', 1],
    ] as const)('refuses a turn starting at %s with %i eliminations', async (phase, start) => {
      const data = secondSeat(phase, start);
      jest.mocked(saveCustomScenario).mockClear();
      await expect(importAndSaveScenarioFromFile(asFile(data))).rejects.toThrow(/eliminat/i);
      await expect(
        importScenarioFromFile(asFile({ kind: 'ringrift_sandbox_fixture_v1', state: data.state }))
      ).rejects.toThrow(/eliminat/i);
      expect(saveCustomScenario).not.toHaveBeenCalled();
    });

    it.each([
      ['ring_placement', 2],
      ['territory_processing', 1],
      ['forced_elimination', 2],
    ] as const)('keeps a valid %s turn at %i eliminations', async (phase, start) => {
      const data = secondSeat(phase, start);
      const loaded = await importScenarioFromFile(asFile(data));
      expect(loaded.state).toMatchObject({ currentPlayer: 2, turnPoints: data.state.turnPoints });
    });

    it('accepts a finished game where the winner did not take the last turn', async () => {
      const data = secondSeat('game_over', 5);
      const state = { ...data.state, gameStatus: 'completed', winner: 2 };
      const loaded = await importScenarioFromFile(asFile({ ...data, state }));
      expect(loaded.state).toMatchObject({ winner: 2, turnPoints: state.turnPoints });
    });
  });

  it.each([
    ['board mismatch', { boardType: 'hex8' }],
    ['unknown board', { boardType: 'other' }],
    ['seat count', { playerCount: 3 }],
    ['no players', { playerCount: 0 }],
  ] as const)('refuses %s before saving', async (_case, fields) => {
    const data = { ...scenario(), ...fields };
    jest.mocked(saveCustomScenario).mockClear();
    await expect(importAndSaveScenarioFromFile(asFile(data))).rejects.toThrow('Invalid scenario');
    expect(saveCustomScenario).not.toHaveBeenCalled();
  });

  it.each([
    'board',
    'players',
    'currentPlayer',
    'currentPhase',
    'board size',
    'zero seat',
    'unknown phase',
    'duplicate seat',
    'winner',
    'current seat',
    'malformed stack',
    'out of range',
    'overlap',
    'wrong owner',
    'wrong key',
  ])('rejects unusable %s before replacing a scenario', async (field) => {
    const data = scenario();
    const state = data.state;
    if (['board', 'players', 'currentPlayer', 'currentPhase'].includes(field))
      Reflect.deleteProperty(state, field);
    else if (field === 'board size') state.board.size = 19;
    else if (field === 'zero seat') state.players[0].playerNumber = 0;
    else if (field === 'unknown phase') state.currentPhase = 'broken';
    else if (field === 'duplicate seat') state.players[1].playerNumber = 1;
    else if (field === 'winner') state.winner = 4;
    else if (field === 'current seat') state.currentPlayer = 3;
    else {
      const x = field === 'out of range' ? 44 : 1;
      const key = x + ',1';
      state.board.stacks[key] = {
        position: { x: field === 'wrong key' ? 2 : x, y: 1 },
        rings: [1],
        controllingPlayer: field === 'wrong owner' ? 2 : 1,
        stackHeight: field === 'malformed stack' ? 0 : 1,
        capHeight: 1,
      };
      if (field === 'overlap') state.board.collapsedSpaces[key] = 1;
    }
    jest.mocked(saveCustomScenario).mockClear();
    await expect(importAndSaveScenarioFromFile(asFile(data))).rejects.toThrow('Invalid scenario');
    expect(saveCustomScenario).not.toHaveBeenCalled();
  });

  it('infers the seat count when optional metadata is absent', async () => {
    const data = scenario();
    data.state.players.push({ ...data.state.players[0], playerNumber: 3 });
    const loaded = await importScenarioFromFile(
      asFile({ id: data.id, name: data.name, boardType: data.boardType, state: data.state })
    );
    expect(loaded.playerCount).toBe(3);
    expect(loaded.tags).toEqual([]);
  });
});
