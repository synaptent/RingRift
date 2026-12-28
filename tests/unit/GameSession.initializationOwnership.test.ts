import { GameEngine } from '../../src/server/game/GameEngine';
import { GameSessionManager } from '../../src/server/game/GameSessionManager';
import { globalAIEngine } from '../../src/server/game/ai/AIEngine';

const mockFindGame = jest.fn();

jest.mock('../../src/server/database/connection', () => ({
  getDatabaseClient: () => ({ game: { findUnique: mockFindGame } }),
}));
jest.mock('../../src/server/services/PythonRulesClient', () => ({ PythonRulesClient: jest.fn() }));
jest.mock('../../src/server/cache/redis', () => ({ getCacheService: () => null }));

const id = 'restore-seat-owner';
const seat = `ai-${id}-2`;
const saved = (extra: Record<string, unknown> = {}) => ({
  id,
  boardType: 'square8',
  status: 'active',
  maxPlayers: 2,
  isRated: false,
  player1Id: 'human',
  player1: { id: 'human', username: 'P1' },
  player2Id: null,
  timeControl: { type: 'rapid', initialTime: 300, increment: 0 },
  gameState: { aiOpponents: { count: 1, difficulty: [4], personaIds: ['defensive'] }, ...extra },
  rngSeed: 1234,
  moves: [],
});

describe('publishing AI seats when a session is restored', () => {
  let manager: GameSessionManager;
  beforeEach(() => {
    jest.useFakeTimers();
    mockFindGame.mockReset();
    manager = new GameSessionManager({} as never, new Map());
  });

  afterEach(() => {
    manager.stopCleanupInterval();
    manager.getSession(id)?.terminate();
    globalAIEngine.clearGame(id);
    jest.restoreAllMocks();
    jest.useRealTimers();
  });

  it('rejects the saved clock without publishing seats and registers the corrected retry', async () => {
    mockFindGame
      .mockResolvedValueOnce(saved({ _restartClock: { checkpoint: 1 } }))
      .mockResolvedValueOnce(saved());
    await expect(manager.getOrCreateSession(id)).rejects.toThrow('Invalid saved running clock');
    expect(manager.hasSession(id)).toBe(false);
    expect(globalAIEngine.getAllAIPlayerNumbers(id)).toEqual([]);

    const session = await manager.getOrCreateSession(id);
    const profile = { difficulty: 4, mode: 'service', personaId: 'defensive' };
    expect(session.getGameState().players[1]).toMatchObject({
      id: seat,
      type: 'ai',
      playerNumber: 2,
      isReady: true,
      aiProfile: profile,
    });
    expect(globalAIEngine.getAllAIPlayerNumbers(id)).toEqual([2]);
    expect(globalAIEngine.getAIConfig(2, id)).toMatchObject(profile);
  });

  it('does not overwrite or clear a registered seat on a failed restore', async () => {
    globalAIEngine.createAIFromProfile(2, { difficulty: 2, mode: 'service' }, id);
    const prior = globalAIEngine.getAIConfig(2, id);
    const configure = jest.spyOn(globalAIEngine, 'createAIFromProfile');
    const clear = jest.spyOn(globalAIEngine, 'clearGame');
    mockFindGame.mockResolvedValue(saved({ _localOpponents: ['missing'] }));
    await expect(manager.getOrCreateSession(id)).rejects.toThrow('Invalid saved local opponent');
    expect(globalAIEngine.getAIConfig(2, id)).toStrictEqual(prior);
    expect(configure).not.toHaveBeenCalled();
    expect(clear).not.toHaveBeenCalled();
  });

  it('rejects an out-of-sequence replay without leaving a bot behind', async () => {
    mockFindGame.mockResolvedValue({
      ...saved(),
      moves: [
        {
          id: 'out-of-order',
          moveNumber: 2,
          timestamp: new Date(1000),
          moveType: 'place_ring',
          moveData: { player: 1, to: { x: 1, y: 1 } },
          playerId: 'human',
        },
      ],
    });
    await expect(manager.getOrCreateSession(id)).rejects.toThrow('Invalid replay sequence');
    expect(globalAIEngine.getAllAIPlayerNumbers(id)).toEqual([]);
  });

  it('rejects malformed recovery before replay or seat registration and accepts a clean retry', async () => {
    const makeMove = jest.spyOn(GameEngine.prototype, 'makeMove');
    const configure = jest.spyOn(globalAIEngine, 'createAIFromProfile');
    const row = { id: 'opening', playerId: 'human', moveNumber: 1, timestamp: new Date(1000) };

    const attemptRecovery = async (to: { x: number; y: number; z?: number }) => {
      makeMove.mockClear();
      configure.mockClear();
      mockFindGame.mockResolvedValueOnce({
        ...saved(),
        moves: [
          {
            ...row,
            moveType: 'recovery_slide',
            moveData: { player: 1, from: { x: 3, y: 3 }, to },
          },
        ],
      });
      const error = await manager.getOrCreateSession(id).then(
        () => undefined,
        (reason: Error) => reason.message
      );
      // A later reload can clear stale seats. Inspect the registry before retrying.
      return {
        error,
        replayCalls: makeMove.mock.calls.length,
        registrations: configure.mock.calls.length,
        seats: globalAIEngine.getAllAIPlayerNumbers(id),
        cached: manager.hasSession(id),
      };
    };

    const unpublished = { registrations: 0, seats: [], cached: false };
    expect(await attemptRecovery({ x: 3, y: 4, z: 5 })).toEqual({
      ...unpublished,
      error: 'Invalid recovery coordinates at move 1',
      replayCalls: 0,
    });
    // With valid geometry the engine must reject recovery at the opening.
    expect(await attemptRecovery({ x: 3, y: 4 })).toEqual({
      ...unpublished,
      error: expect.stringMatching(/^Replay failed at move 1 /),
      replayCalls: 1,
    });

    makeMove.mockClear();
    configure.mockClear();
    mockFindGame.mockResolvedValueOnce({
      ...saved(),
      moves: [
        {
          ...row,
          moveType: 'place_ring',
          moveData: { player: 1, to: { x: 1, y: 1 }, placementCount: 1 },
        },
      ],
    });
    const session = await manager.getOrCreateSession(id);
    expect(manager.getSession(id)).toBe(session);
    expect(session.getGameState().moveHistory).toMatchObject([{ type: 'place_ring', player: 1 }]);
    expect(makeMove).toHaveBeenCalledTimes(1);
    expect(configure).toHaveBeenCalledTimes(1);
    expect(globalAIEngine.getAllAIPlayerNumbers(id)).toEqual([2]);
    expect(globalAIEngine.getAIConfig(2, id)).toMatchObject({
      difficulty: 4,
      mode: 'service',
      personaId: 'defensive',
    });
  });

  it('validates an outstanding offer before registering a local substitute', async () => {
    mockFindGame.mockResolvedValue(saved({ _localOpponents: [seat], _pendingAI: {} }));
    await expect(manager.getOrCreateSession(id)).rejects.toThrow('Saved opponent offer');
    expect(globalAIEngine.getAllAIPlayerNumbers(id)).toEqual([]);
  });

  it('registers just the recovered profile for a valid local substitute', async () => {
    const configure = jest.spyOn(globalAIEngine, 'createAIFromProfile');
    mockFindGame.mockResolvedValue(saved({ _localOpponents: [seat] }));
    await manager.getOrCreateSession(id);
    expect(globalAIEngine.getAIConfig(2, id)).toMatchObject({
      difficulty: 4,
      mode: 'local_heuristic',
    });
    expect(configure).toHaveBeenCalledTimes(1);
  });

  it('keeps a fresh seat configuration failure nonfatal', async () => {
    jest.spyOn(globalAIEngine, 'createAIFromProfile').mockImplementationOnce(() => {
      throw new Error('configuration unavailable');
    });
    mockFindGame.mockResolvedValue(saved());
    const session = await manager.getOrCreateSession(id);
    expect(manager.getSession(id)).toBe(session);
    expect(globalAIEngine.getAllAIPlayerNumbers(id)).toEqual([]);
  });
});
