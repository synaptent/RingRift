import '@testing-library/jest-dom';
import { openRecording } from './SelfPlayBrowser.testutil';

describe('SelfPlayBrowser – self-play move normalization', () => {
  const originalFetch = global.fetch;

  beforeEach(() => {
    jest.resetAllMocks();
  });

  afterEach(() => {
    global.fetch = originalFetch;
  });

  it('preserves a dedicated forced_elimination in selfPlayMeta.moves', async () => {
    const forcedMove = {
      id: 'm2',
      type: 'forced_elimination',
      player: 1,
      from: null,
      to: { x: 4, y: 0, z: null },
      timestamp: '2025-12-01T10:56:51.370554',
      thinkTime: 0,
      moveNumber: 2,
    };

    const placeMove = {
      id: 'm1',
      type: 'place_ring',
      player: 1,
      from: null,
      to: { x: 0, y: 0, z: null },
      timestamp: '2025-12-01T10:56:51.370554',
      thinkTime: 0,
      moveNumber: 1,
    };

    const { load } = await openRecording(
      { gameId: 'game-1', totalMoves: 2, totalTurns: 2 },
      {
        moves: [
          {
            moveNumber: 1,
            turnNumber: 1,
            player: 1,
            phase: 'ring_placement',
            moveType: 'place_ring',
            move: placeMove,
            thinkTimeMs: 0,
            engineEval: null,
          },
          {
            moveNumber: 2,
            turnNumber: 2,
            player: 1,
            phase: 'territory_processing',
            moveType: 'forced_elimination',
            move: forcedMove,
            thinkTimeMs: 0,
            engineEval: null,
          },
        ],
      }
    );

    const scenario = await load();
    expect(scenario.selfPlayMeta).toBeDefined();
    const moves = scenario.selfPlayMeta?.moves;
    expect(moves).toBeDefined();
    expect(moves).toHaveLength(2);

    const [first, second] = moves ?? [];
    expect(first.type).toBe('place_ring');
    expect(second.type).toBe('forced_elimination');
    expect(second.to).toEqual(forcedMove.to);
    expect(first.timestamp).toBeInstanceOf(Date);
    expect(second.timestamp).toBeInstanceOf(Date);
  });
});
