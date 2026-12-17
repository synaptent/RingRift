const mockGameCreate = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(() => ({
    game: { create: mockGameCreate },
  })),
}));

jest.mock('../../src/server/utils/logger', () => ({
  logger: { info: jest.fn(), warn: jest.fn(), error: jest.fn(), debug: jest.fn() },
}));

import { GameEngine } from '../../src/server/game/GameEngine';
import {
  applyDecisionPhaseFixtureIfNeeded,
  createDecisionPhaseFixtureGame,
} from '../../src/server/game/testFixtures/decisionPhaseFixtures';
import {
  BOARD_CONFIGS,
  positionToString,
  type Player,
  type TimeControl,
} from '../../src/shared/types/game';

describe('decision-phase fixture persistence', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    mockGameCreate.mockResolvedValue({ id: 'fixture-game-123' });
  });

  it('persists the registered opponent as Player 2', async () => {
    await expect(
      createDecisionPhaseFixtureGame({
        creatorUserId: 'user-123',
        secondPlayerUserId: 'user-456',
        scenario: 'line_processing',
        isRated: false,
      })
    ).resolves.toBe('fixture-game-123');

    expect(mockGameCreate).toHaveBeenCalledWith({
      data: expect.objectContaining({
        maxPlayers: 2,
        player1Id: 'user-123',
        player2Id: 'user-456',
      }),
    });
  });

  it('lets the canonical adapter resolve the line timeout fixture in one move', async () => {
    const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
    const players: Player[] = [1, 2].map((playerNumber) => ({
      id: `player-${playerNumber}`,
      username: `Player ${playerNumber}`,
      playerNumber,
      type: 'human',
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: BOARD_CONFIGS.square8.ringsPerPlayer,
      eliminatedRings: 0,
      territorySpaces: 0,
    }));
    const engine = new GameEngine('fixture-game-123', 'square8', players, timeControl, false);

    expect(
      applyDecisionPhaseFixtureIfNeeded(engine, {
        fixture: { kind: 'decision_phase_fixture', scenario: 'line_processing', version: 1 },
      })
    ).toBe(true);

    const processLineMove = engine.getValidMoves(1).find((move) => move.type === 'process_line');
    expect(processLineMove).toBeDefined();
    if (!processLineMove) {
      throw new Error('Expected the line fixture to expose a process_line move');
    }

    const result = await engine.makeMoveById(1, processLineMove.id);

    expect(result.success).toBe(true);
    expect(engine.getGameState().currentPhase).not.toBe('line_processing');
  });

  it('offers a claim and rotates after skipping the territory timeout fixture', async () => {
    const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
    const players: Player[] = [1, 2].map((playerNumber) => ({
      id: `player-${playerNumber}`,
      username: `Player ${playerNumber}`,
      playerNumber,
      type: 'human',
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: BOARD_CONFIGS.square8.ringsPerPlayer,
      eliminatedRings: 0,
      territorySpaces: 0,
    }));
    const engine = new GameEngine('fixture-game-123', 'square8', players, timeControl, false);

    expect(
      applyDecisionPhaseFixtureIfNeeded(engine, {
        fixture: { kind: 'decision_phase_fixture', scenario: 'territory_processing', version: 1 },
      })
    ).toBe(true);

    const territoryMoves = engine
      .getValidMoves(1)
      .filter((move) => move.type === 'choose_territory_option');

    expect(territoryMoves.length).toBeGreaterThan(0);
    expect(territoryMoves[0]?.disconnectedRegions?.[0]?.isDisconnected).toBe(true);

    const state = engine.getGameState();
    for (const key of state.board.markers.keys()) {
      expect(state.board.stacks.has(key)).toBe(false);
    }
    const skip = engine.getValidMoves(1).find((move) => move.type === 'skip_territory_processing');
    if (!skip) throw new Error('Expected a voluntary skip in the territory fixture');
    expect(await engine.makeMoveById(1, skip.id)).toMatchObject({ success: true });
    expect(engine.getGameState()).toMatchObject({
      currentPlayer: 2,
      currentPhase: 'ring_placement',
    });
  });

  it('applies a canonical continuation move from the chain-capture timeout fixture', async () => {
    const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
    const players: Player[] = [1, 2].map((playerNumber) => ({
      id: `player-${playerNumber}`,
      username: `Player ${playerNumber}`,
      playerNumber,
      type: 'human',
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: BOARD_CONFIGS.square8.ringsPerPlayer,
      eliminatedRings: 0,
      territorySpaces: 0,
    }));
    const engine = new GameEngine('fixture-game-123', 'square8', players, timeControl, false);

    expect(
      applyDecisionPhaseFixtureIfNeeded(engine, {
        fixture: { kind: 'decision_phase_fixture', scenario: 'chain_capture_choice', version: 1 },
      })
    ).toBe(true);

    const state = engine.getGameState();
    const continuationMoves = engine
      .getValidMoves(1)
      .filter((move) => move.type === 'continue_capture_segment');

    expect(state.currentPhase).toBe('chain_capture');
    expect(state.chainCapturePosition).toEqual(continuationMoves[0]?.from);
    expect(continuationMoves.length).toBeGreaterThan(1);

    const selectedMove = continuationMoves[0];
    if (!selectedMove) throw new Error('Expected a chain-capture continuation');
    const result = await engine.makeMoveById(1, selectedMove.id);

    expect(result.success).toBe(true);
    expect(engine.getGameState().moveHistory).toContainEqual(
      expect.objectContaining({
        type: 'continue_capture_segment',
        from: selectedMove.from,
        to: selectedMove.to,
        captureTarget: selectedMove.captureTarget,
      })
    );
  });

  it('reaches territory victory through the canonical near-victory fixture choice', async () => {
    const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
    const players: Player[] = [1, 2].map((playerNumber) => ({
      id: `player-${playerNumber}`,
      username: `Player ${playerNumber}`,
      playerNumber,
      type: 'human',
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: BOARD_CONFIGS.square8.ringsPerPlayer,
      eliminatedRings: 0,
      territorySpaces: 0,
    }));
    const engine = new GameEngine('fixture-game-123', 'square8', players, timeControl, false);

    expect(
      applyDecisionPhaseFixtureIfNeeded(engine, {
        fixture: {
          kind: 'decision_phase_fixture',
          scenario: 'near_victory_territory',
          version: 1,
        },
      })
    ).toBe(true);

    const territoryMove = engine
      .getValidMoves(1)
      .find((move) => move.type === 'choose_territory_option');
    expect(territoryMove).toBeDefined();
    if (!territoryMove) throw new Error('Expected the near-victory territory choice');

    const result = await engine.makeMoveById(1, territoryMove.id);

    expect(result.success).toBe(true);
    expect(result.gameResult).toMatchObject({ reason: 'territory_control', winner: 1 });
    expect(result.gameState?.gameStatus).toBe('completed');
  });

  it('reaches elimination victory through the canonical marker-landing fixture move', async () => {
    const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };
    const players: Player[] = [1, 2].map((playerNumber) => ({
      id: `player-${playerNumber}`,
      username: `Player ${playerNumber}`,
      playerNumber,
      type: 'human',
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: BOARD_CONFIGS.square8.ringsPerPlayer,
      eliminatedRings: 0,
      territorySpaces: 0,
    }));
    const engine = new GameEngine('fixture-game-123', 'square8', players, timeControl, false);

    expect(
      applyDecisionPhaseFixtureIfNeeded(engine, {
        fixture: {
          kind: 'decision_phase_fixture',
          scenario: 'near_victory_elimination',
          version: 1,
        },
      })
    ).toBe(true);

    const before = engine.getGameState();
    expect(before.players[0]?.eliminatedRings).toBe(before.victoryThreshold - 1);
    expect(before.board.markers.has(positionToString({ x: 4, y: 3 }))).toBe(true);

    const winningMove = engine
      .getValidMoves(1)
      .find(
        (move) =>
          move.type === 'move_stack' &&
          move.from?.x === 3 &&
          move.from.y === 3 &&
          move.to.x === 4 &&
          move.to.y === 3
      );
    expect(winningMove).toBeDefined();
    if (!winningMove) throw new Error('Expected the marker-landing fixture move');

    const result = await engine.makeMoveById(1, winningMove.id);

    expect(result.success).toBe(true);
    expect(result.gameResult).toMatchObject({ reason: 'ring_elimination', winner: 1 });
    expect(result.gameState?.gameStatus).toBe('completed');
  });
});
