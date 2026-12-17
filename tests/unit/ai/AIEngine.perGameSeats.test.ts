import { AIEngine } from '../../../src/server/game/ai/AIEngine';

describe('AIEngine per-game AI seats', () => {
  it('keeps two games with an AI in the same seat apart', () => {
    const engine = new AIEngine();
    engine.createAIFromProfile(2, { difficulty: 2, mode: 'service' }, 'game-a');
    engine.createAIFromProfile(2, { difficulty: 9, mode: 'service' }, 'game-b');

    expect(engine.getAIConfig(2, 'game-a')?.difficulty).toBe(2);
    expect(engine.getAIConfig(2, 'game-b')?.difficulty).toBe(9);
    expect(engine.getAllAIPlayerNumbers('game-a')).toEqual([2]);
  });

  it('clearGame removes only that game', () => {
    const engine = new AIEngine();
    engine.createAIFromProfile(2, { difficulty: 2, mode: 'service' }, 'game-a');
    engine.createAIFromProfile(2, { difficulty: 9, mode: 'service' }, 'game-b');

    engine.clearGame('game-a');

    expect(engine.getAIConfig(2, 'game-a')).toBeUndefined();
    expect(engine.getAIConfig(2, 'game-b')?.difficulty).toBe(9);
  });

  it('still serves callers that configured a seat without a game id', () => {
    const engine = new AIEngine();
    engine.createAIFromProfile(1, { difficulty: 4, mode: 'service' });

    expect(engine.getAIConfig(1)?.difficulty).toBe(4);
    expect(engine.getAIConfig(1, 'any-game')?.difficulty).toBe(4);
  });
});
