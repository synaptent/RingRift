import type { Server as SocketIOServer } from 'socket.io';
import { GameSession } from '../../src/server/game/GameSession';
import { getDatabaseClient } from '../../src/server/database/connection';
import { PythonRulesClient } from '../../src/server/services/PythonRulesClient';

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: jest.fn(),
}));

jest.mock('../../src/server/services/PythonRulesClient', () => ({
  PythonRulesClient: jest.fn().mockImplementation(() => ({})),
}));

const mockedGetDatabaseClient = getDatabaseClient as jest.MockedFunction<typeof getDatabaseClient>;

/**
 * Integration-style test that exercises GameSession.handleAIFatalFailure
 * directly and verifies the current last-resort recovery behaviour (added on
 * purpose in "fix AI stalling": the session applies the first valid move so the
 * game does not stall, instead of abandoning the game):
 *   - the first valid move for the failed AI player is applied via the rules facade,
 *   - the move is persisted and broadcast, and the next AI turn is scheduled,
 *   - the session is not marked abandoned and no game_error / game_over is emitted.
 *
 * This complements the AI resilience tests (which focus on AIEngine and
 * AIServiceClient) by asserting the session-level behaviour for the
 * fatal AI failure path.
 */
describe('GameSession AI fatal failure integration', () => {
  const gameId = 'ai-fatal-failure-game-1';

  function createSession() {
    const roomEmitter = {
      emit: jest.fn(),
    };

    const io = {
      to: jest.fn(() => roomEmitter),
      sockets: {
        adapter: { rooms: new Map() },
        sockets: new Map(),
      },
    } as unknown as SocketIOServer;

    // Minimal Prisma mock: only the game.update used on the session path.
    const mockPrisma = {
      game: {
        update: jest.fn(async (args: any) => ({ id: gameId, ...args.data })),
      },
    } as any;

    mockedGetDatabaseClient.mockReturnValue(mockPrisma);

    const session = new GameSession(
      gameId,
      io,
      new PythonRulesClient() as any,
      new Map<string, string>()
    ) as any;

    // Stub out a minimal GameState so that handleAIFatalFailure can
    // build fallback telemetry.
    const stubState = {
      id: gameId,
      gameStatus: 'active',
      boardType: 'square8',
      currentPlayer: 1,
      currentPhase: 'ring_placement',
      players: [
        {
          playerNumber: 1,
          eliminatedRings: 2,
          territorySpaces: 10,
          ringsInHand: 3,
        },
      ],
      spectators: [],
      moveHistory: [],
      history: [],
      rngSeed: 42,
      board: {},
    } as any;

    const validMoves = [
      { id: 'm1', type: 'place_ring', player: 1, to: { x: 0, y: 0 } },
      { id: 'm2', type: 'place_ring', player: 1, to: { x: 1, y: 0 } },
    ];

    session.gameEngine = {
      getGameState: jest.fn(() => stubState),
      getValidMoves: jest.fn(() => validMoves),
    };
    session.rulesFacade = {
      applyMove: jest.fn(async () => ({ success: true, gameState: stubState })),
    };
    session.persistAIMove = jest.fn(async () => undefined);
    session.broadcastUpdate = jest.fn(async () => undefined);
    session.maybePerformAITurn = jest.fn(async () => undefined);

    return { session, io, roomEmitter, validMoves };
  }

  it('applies the first valid move, keeps the game going and does not abandon it', async () => {
    const { session, io, roomEmitter, validMoves } = createSession();

    await session.handleAIFatalFailure(1, 'AI service and local fallback exhausted');

    expect(session.gameEngine.getValidMoves).toHaveBeenCalledWith(1);
    expect(session.rulesFacade.applyMove).toHaveBeenCalledTimes(1);
    expect(session.rulesFacade.applyMove).toHaveBeenCalledWith(validMoves[0]);
    expect(session.persistAIMove).toHaveBeenCalledWith(1, 'place_ring', expect.anything());
    expect(session.broadcastUpdate).toHaveBeenCalledTimes(1);
    // The game continues: the next AI turn is scheduled.
    expect(session.maybePerformAITurn).toHaveBeenCalledTimes(1);

    // No abandonment: no game_error / game_over, and no abandoned status.
    expect((io as any).to).not.toHaveBeenCalled();
    const events = roomEmitter.emit.mock.calls.map(([event]) => event);
    expect(events).not.toContain('game_error');
    expect(events).not.toContain('game_over');
    const status = session.getSessionStatusSnapshot();
    expect(status?.kind).not.toBe('abandoned');
  });

  it('does not apply or schedule anything when no valid move exists', async () => {
    const { session } = createSession();
    session.gameEngine.getValidMoves = jest.fn(() => []);

    await session.handleAIFatalFailure(1, 'AI service and local fallback exhausted');

    expect(session.rulesFacade.applyMove).not.toHaveBeenCalled();
    expect(session.maybePerformAITurn).not.toHaveBeenCalled();
  });
});
