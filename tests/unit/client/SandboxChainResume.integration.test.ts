import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { addStack } from '../../utils/fixtures';

describe.each(['square8', 'hex8'] as const)('%s local continuation on re-entry', (boardType) => {
  it('takes a legal continuation on the board and records it once', async () => {
    const engine = new ClientSandboxEngine({
      config: { boardType, numPlayers: 2, playerKinds: ['ai', 'human'] },
      interactionHandler: {
        requestChoice: jest.fn().mockRejectedValue(new Error('Unexpected prompt')),
      },
    });
    engine.configureOpponents(true);
    // Standalone mid-chain fixture. Only the next action is under test.
    const state = engine.getGameState();
    const at = (x: number) => (boardType === 'hex8' ? { x, y: 0, z: -x } : { x: x + 3, y: 3 });
    const from = at(0);
    const target = at(1);
    state.gameStatus = 'active';
    state.currentPlayer = 1;
    state.currentPhase = 'chain_capture';
    state.chainCapturePosition = from;
    addStack(state.board, from, 1, 2);
    addStack(state.board, target, 2);
    Object.assign(engine, { gameState: state });
    const legal = engine
      .getValidMoves(1)
      .filter((move) => move.type === 'continue_capture_segment');
    expect(legal.length).toBeGreaterThan(1);
    expect(legal.every((move) => move.player === 1)).toBe(true);
    await engine.maybeRunAITurn(() => 0);
    const after = engine.getGameState();
    const continuations = after.moveHistory.filter(
      (move) => move.type === 'continue_capture_segment'
    );
    expect(continuations).toHaveLength(1);
    expect(continuations[0]).toMatchObject({ player: 1, from, captureTarget: target, to: at(2) });
    expect(after.currentPhase).not.toBe('chain_capture');
  });
});
