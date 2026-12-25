import { GameSessionManager } from '../../src/server/game/GameSessionManager';

describe('GameSessionManager.shutdown() fault isolation', () => {
  it('suspends, checkpoints, and clears remaining sessions when one suspendForRestart throws', async () => {
    const manager = new GameSessionManager({} as never, new Map());
    const savedSecond = jest.fn().mockResolvedValue(undefined);
    const firstSession = {
      suspendForRestart: jest.fn(() => {
        throw new Error('corrupt session state');
      }),
    };
    const secondSession = {
      suspendForRestart: jest.fn(() => savedSecond),
    };

    const sessionsMap = (
      manager as unknown as { sessions: Map<string, { session: unknown; lastActivityAt: number }> }
    ).sessions;
    sessionsMap.set('game-bad', { session: firstSession, lastActivityAt: Date.now() });
    sessionsMap.set('game-good', { session: secondSession, lastActivityAt: Date.now() });

    try {
      await expect(manager.shutdown()).rejects.toThrow(/Could not save 1 active clock/);
      expect(firstSession.suspendForRestart).toHaveBeenCalledTimes(1);
      expect(secondSession.suspendForRestart).toHaveBeenCalledTimes(1);
      expect(savedSecond).toHaveBeenCalledTimes(1);
      expect(manager.getSessionCount()).toBe(0);
    } finally {
      manager.stopCleanupInterval();
    }
  });
});
