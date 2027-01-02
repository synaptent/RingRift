import { GameEngine } from '../../src/server/game/GameEngine';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type { BoardState, GameState, Move, RulesOptions } from '../../src/shared/types/game';
import { addMarker, addStack, pos } from '../utils/fixtures';
import { snapshotFromGameState } from '../utils/stateSnapshots';

/**
 * The same captures played on the server and in the sandbox, each through the
 * entry that a real game uses, must leave the same game behind.
 */

/** The classic rules for two players, written out so that new defaults don't change these games. */
const CLASSIC: RulesOptions = { swapRuleEnabled: false };

type Payload = Omit<Move, 'id' | 'timestamp' | 'moveNumber'>;

function setState(engine: GameEngine | ClientSandboxEngine, state: GameState): void {
  (engine as unknown as { gameState: GameState }).gameState = state;
}

/** Player 1 is about to move, on the same board on the server and in the sandbox. */
function startBoth(arrange: (board: BoardState) => void) {
  const sandbox = new ClientSandboxEngine({
    config: {
      boardType: 'square8',
      numPlayers: 2,
      playerKinds: ['human', 'human'],
      rulesOptions: CLASSIC,
    },
    interactionHandler: { requestChoice: jest.fn() },
  });
  const start = sandbox.getGameState();
  arrange(start.board);
  for (const stack of start.board.stacks.values()) {
    for (const owner of stack.rings) start.players[owner - 1].ringsInHand--;
  }
  start.currentPhase = 'movement';

  const server = new GameEngine(
    'capture-markers',
    'square8',
    start.players.map((p) => ({ ...p })),
    start.timeControl,
    false,
    undefined,
    undefined,
    CLASSIC
  );
  setState(server, { ...structuredClone(start), id: 'capture-markers' });
  setState(sandbox, start);

  return {
    sandbox,
    async play(move: Payload): Promise<GameState> {
      const result = await server.makeMove(move);
      expect(result).toMatchObject({ success: true });
      const moveNumber = sandbox.getGameState().moveHistory.length + 1;
      await sandbox.applyCanonicalMove({
        ...move,
        id: `capture-${moveNumber}`,
        timestamp: new Date(0),
        moveNumber,
      } as Move);

      const after = sandbox.getGameState();
      expect(snapshotFromGameState('same', after)).toEqual(
        snapshotFromGameState('same', server.getGameState())
      );
      return after;
    },
  };
}

const capture = (
  type: 'overtaking_capture' | 'continue_capture_segment',
  from: Move['to'],
  captureTarget: Move['to'],
  to: Move['to']
): Payload => ({ type, player: 1, from, captureTarget, to, thinkTime: 0 }) as Payload;

describe('Captures on the server and in the sandbox (classic rules)', () => {
  it('handles the markers under a capture and the own marker it lands on', async () => {
    const { play } = startBoth((board) => {
      addStack(board, pos(2, 1), 1, 2);
      addStack(board, pos(2, 3), 2, 2);
      addMarker(board, pos(2, 2), 1);
      addMarker(board, pos(2, 4), 2);
      addMarker(board, pos(2, 5), 1);
    });

    const after = await play(capture('overtaking_capture', pos(2, 1), pos(2, 3), pos(2, 5)));

    expect([...after.board.collapsedSpaces]).toEqual([['2,2', 1]]);
    expect([...after.board.markers].map(([key, m]) => [key, m.player]).sort()).toEqual([
      ['2,1', 1],
      ['2,4', 1],
    ]);
    // Landing on a marker cost the top ring; the captured one is at the bottom.
    expect(after.board.stacks.get('2,5')?.rings).toEqual([1, 2]);
    expect(after.board.stacks.get('2,3')?.rings).toEqual([2]);
    expect(after.players.map((p) => p.eliminatedRings)).toEqual([1, 0]);
    expect([after.currentPlayer, after.currentPhase]).toEqual([2, 'ring_placement']);
  });

  it('plays a chain of two captures', async () => {
    const { play, sandbox } = startBoth((board) => {
      addStack(board, pos(3, 3), 1, 2);
      addStack(board, pos(5, 3), 2, 2);
      addStack(board, pos(6, 2), 2, 2);
    });

    const first = await play(capture('overtaking_capture', pos(3, 3), pos(5, 3), pos(7, 3)));
    expect([first.currentPlayer, first.currentPhase]).toEqual([1, 'chain_capture']);
    expect(
      sandbox
        .getValidMoves(1)
        .some((m) => m.type === 'continue_capture_segment' && m.to.x === 4 && m.to.y === 0)
    ).toBe(true);

    const after = await play(capture('continue_capture_segment', pos(7, 3), pos(6, 2), pos(4, 0)));

    expect(after.board.stacks.get('4,0')?.rings).toEqual([1, 1, 2, 2]);
    expect(after.board.stacks.get('5,3')?.rings).toEqual([2]);
    expect(after.board.stacks.get('6,2')?.rings).toEqual([2]);
    expect([...after.board.markers.keys()].sort()).toEqual(['3,3', '7,3']);
    expect([after.currentPlayer, after.currentPhase]).toEqual([2, 'ring_placement']);
  });
});
