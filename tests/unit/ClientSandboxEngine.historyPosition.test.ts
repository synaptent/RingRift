import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';
import { buildScenario } from '../../src/client/sandbox/statePersistence';
import { appendHistoryEntry } from '../../src/client/sandbox/sandboxHistoryManager';
import type { GameState } from '../../src/shared/types/game';

const handler: SandboxInteractionHandler = {
  async requestChoice() {
    throw new Error('Unexpected choice');
  },
};

function sandbox(boardType: GameState['boardType'] = 'square8') {
  return new ClientSandboxEngine({
    config: { boardType, numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler: handler,
  });
}

function reload(frame: GameState) {
  const saved = buildScenario(frame, { name: 'Rewind' });
  const copy = sandbox(frame.boardType);
  copy.initFromSerializedState(
    JSON.parse(JSON.stringify(saved.state)),
    ['human', 'human'],
    handler
  );
  return copy;
}

describe.each(['square8', 'hex8'] as const)('%s', (boardType) => {
  const cell = (x: number) => (boardType === 'hex8' ? { x, y: 0, z: -x } : { x: x + 3, y: 4 });
  it.each([false, true])(
    'keeps the action list and board together when looking back (swap %s)',
    async (swap) => {
      const game = sandbox(boardType);
      const start = game.getSerializedState();
      start.rulesOptions = { swapRuleEnabled: true };
      game.initFromSerializedState(start, ['human', 'human'], handler);
      await game.handleHumanCellClick(cell(0));
      await game.handleHumanCellClick(cell(2));
      if (swap) expect(game.applySwapSidesForCurrentPlayer()).toBe(true);
      const step = swap ? 5 : 4;
      const beforePlacement = game.getGameState();
      await game.handleHumanCellClick(cell(-1));
      const final = game.getGameState();
      expect(final.moveHistory).toHaveLength(step + 1);

      const frame = game.getStateAtMoveIndex(step);
      if (!frame) throw new Error('Missing frame before the next placement');
      expect(frame.moveHistory).toEqual(beforePlacement.moveHistory);
      expect(frame.history).toEqual(beforePlacement.history);
      const expected = `Move ${step} · Player ${frame.currentPlayer} · Ring placement`;
      expect(buildScenario(frame, { name: 'Selected' }).description).toBe(expected);
      const restored = reload(frame);
      expect(restored.getGameState().moveHistory.map((m) => m.type)).toEqual([
        'place_ring',
        'move_stack',
        'no_line_action',
        'no_territory_action',
        ...(swap ? ['swap_sides'] : []),
      ]);
      expect(restored.getGameState().board.stacks).toEqual(beforePlacement.board.stacks);
      expect(restored.canCurrentPlayerSwapSides()).toBe(!swap);
      expect(game.getGameState().moveHistory).toEqual(final.moveHistory);
    }
  );
});

it('saves the move when the history writer also appends the action', async () => {
  const game = sandbox();
  const before = game.getGameState();
  await game.handleHumanCellClick({ x: 3, y: 4 });
  const placed = game.getGameState();
  // This writer receives the updated board and the action separately.
  let state: GameState = { ...placed, moveHistory: [], history: [] };
  let snapshots: GameState[] = [];
  let opening: GameState | null = null;
  appendHistoryEntry(
    {
      getGameState: () => state,
      updateGameState: (next) => {
        state = next;
      },
      getStateSnapshots: () => snapshots,
      setStateSnapshots: (next) => {
        snapshots = next;
      },
      getInitialStateSnapshot: () => opening,
      setInitialStateSnapshot: (next) => {
        opening = next;
      },
    },
    before,
    placed.moveHistory[0]
  );

  const restored = reload(snapshots[0]);
  expect(restored.getGameState().moveHistory.map((m) => m.type)).toEqual(['place_ring']);
  expect(restored.getStateAtMoveIndex(0)?.board.stacks.size).toBe(0);
  expect(restored.getGameState().board.stacks).toEqual(placed.board.stacks);
  expect(snapshots[0].history).toEqual(state.history);
  expect(snapshots[0].history).not.toBe(state.history);
  expect(snapshots[0].moveHistory).not.toBe(state.moveHistory);
});
