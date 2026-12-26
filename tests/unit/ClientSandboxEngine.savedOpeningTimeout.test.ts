import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';

describe.each(['square8', 'hex8'] as const)('reopened %s history', (boardType) => {
  it.each([3, 4])(
    'keeps the saved opening after the first timeout with %i seats',
    async (numPlayers) => {
      const playerKinds = Array(numPlayers).fill('human');
      const interactionHandler = { requestChoice: jest.fn() };
      const create = () =>
        new ClientSandboxEngine({
          config: { boardType, numPlayers, playerKinds },
          interactionHandler,
        });
      const game = create();
      const where = boardType === 'square8' ? { x: 3, y: 3 } : { x: 0, y: 0, z: 0 };
      expect(await game.tryPlaceRings(where, 1)).toBe(true);
      const opening = game.getSerializedOpening();
      if (!opening) throw new Error('Expected the opening to be available');
      const resumed = create();
      const gameId = 'restored-game';
      resumed.initFromSerializedState(
        { ...game.getSerializedState(), gameId },
        playerKinds,
        interactionHandler,
        undefined,
        undefined,
        opening,
        true
      );
      const original = resumed.getSerializedOpening();
      expect(original?.gameId).toBe(gameId);
      expect(resumed.getStateAtMoveIndex(0)?.board.stacks.size).toBe(0);
      expect(resumed.getGameState().history).toHaveLength(0);
      expect(resumed.forfeitOnTime(1)).toBe(true);
      expect(resumed.getStateAtMoveIndex(0)?.board.stacks.size).toBe(0);
      expect(resumed.getStateAtMoveIndex(1)?.board.stacks.size).toBe(1);
      expect(resumed.getStateAtMoveIndex(2)?.board.stacks.size).toBe(0);
      expect(resumed.getSerializedOpening()).toEqual(original);
      expect(resumed.getGameState().moveHistory.map((m) => m.type)).toEqual([
        'place_ring',
        'timeout',
      ]);
    }
  );
});
