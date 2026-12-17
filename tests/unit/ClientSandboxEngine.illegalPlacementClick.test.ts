/**
 * Sandbox: a click on a cell where no placement is legal changes nothing.
 * It used to throw out of the click handler ("Placement would result in a
 * stack with no legal moves or captures"), leaving an unhandled rejection in
 * the page and no feedback.
 */

import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type { SandboxInteractionHandler } from '../../src/client/sandbox/ClientSandboxEngine';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';

const handler: SandboxInteractionHandler = {
  async requestChoice(choice) {
    return {
      choiceId: choice.id,
      playerNumber: choice.playerNumber,
      choiceType: choice.type,
      selectedOption: choice.options[0],
    } as unknown as Awaited<ReturnType<SandboxInteractionHandler['requestChoice']>>;
  },
};

describe('sandbox illegal placement click', () => {
  it('ignores a click on a walled-in corner instead of throwing', async () => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler: handler,
    });
    const serialized = serializeGameState(engine.getGameState()) as unknown as {
      board: { collapsedSpaces: Record<string, number> };
    };
    serialized.board.collapsedSpaces = { '1,0': 2, '0,1': 2, '1,1': 2 };
    engine.initFromSerializedState(serialized as never, ['human', 'human'], handler);

    const corner = { x: 0, y: 0 };
    expect(
      engine.getValidMoves(1).some((m) => m.type === 'place_ring' && m.to?.x === 0 && m.to?.y === 0)
    ).toBe(false);

    await expect(engine.handleHumanCellClick(corner)).resolves.toBeUndefined();
    const after = engine.getGameState();
    expect(after.moveHistory).toHaveLength(0);
    expect(after.board.stacks.size).toBe(0);
    expect(after.players[0].ringsInHand).toBe(18);
    expect(after.currentPhase).toBe('ring_placement');

    // A legal placement still works afterwards.
    await engine.handleHumanCellClick({ x: 3, y: 4 });
    expect(engine.getGameState().moveHistory.map((m) => m.type)).toEqual(['place_ring']);
  });
});
