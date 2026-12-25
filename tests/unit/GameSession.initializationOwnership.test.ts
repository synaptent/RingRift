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

    await manager.getOrCreateSession(id);
    expect(globalAIEngine.getAllAIPlayerNumbers(id)).toEqual([2]);
    expect(globalAIEngine.getAIConfig(2, id)).toMatchObject({
      difficulty: 4,
      mode: 'service',
      personaId: 'defensive',
    });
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
