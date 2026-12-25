/**
 * Sandbox history playback: the state shown for move N is the state after
 * the first N recorded moves.
 *
 * After a human move the sandbox also records the "no line" and "no
 * territory" steps, but saved a playback state only for the move itself.
 * The saved states then ran ahead of the move list: in this 3-click game,
 * stepping to move 3 showed player 2's later placement and move 4 showed
 * nothing.
 *
 * After loading a saved game, the lookup counted history entries (which
 * restart empty on load) instead of moves, so every earlier move showed the
 * current position.
 */

import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import type { SandboxInteractionHandler } from '../../src/client/sandbox/ClientSandboxEngine';
import type { GameState } from '../../src/shared/types/game';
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

const stacks = (s: GameState | null) => (s ? [...s.board.stacks.keys()].sort() : null);

describe('sandbox history playback alignment', () => {
  it('shows the state after exactly N moves at every index', async () => {
    const engine = new ClientSandboxEngine({
      config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
      interactionHandler: handler,
    });
    await engine.handleHumanCellClick({ x: 3, y: 4 }); // P1 places on d4
    await engine.handleHumanCellClick({ x: 3, y: 2 }); // ...and moves it to d6
    await engine.handleHumanCellClick({ x: 5, y: 5 }); // P2 places on f3

    const state = engine.getGameState();
    expect(state.moveHistory.map((m) => m.type)).toEqual([
      'place_ring',
      'move_stack',
      'no_line_action',
      'no_territory_action',
      'place_ring',
    ]);

    const views = [0, 1, 2, 3, 4, 5].map((i) => engine.getStateAtMoveIndex(i));
    expect(views.map(stacks)).toEqual([[], ['3,4'], ['3,2'], ['3,2'], ['3,2'], ['3,2', '5,5']]);
    expect(views.map((v) => v?.currentPlayer)).toEqual([1, 1, 1, 1, 2, 2]);
  });

  it('continues action numbers through repeated saves, including forced no-action phases', async () => {
    const config = {
      boardType: 'square8' as const,
      numPlayers: 2,
      playerKinds: ['human', 'human'] as Array<'human' | 'ai'>,
    };
    const start = () => new ClientSandboxEngine({ config, interactionHandler: handler });
    const reload = (engine: ClientSandboxEngine) => {
      const saved = JSON.parse(JSON.stringify(serializeGameState(engine.getGameState())));
      const next = start();
      next.initFromSerializedState(saved, ['human', 'human'], handler);
      return next;
    };

    const first = start();
    await first.handleHumanCellClick({ x: 3, y: 4 });
    await first.handleHumanCellClick({ x: 3, y: 2 });
    expect(first.getGameState().moveHistory.map((m) => m.moveNumber)).toEqual([1, 2, 3, 4]);

    const second = reload(first);
    await second.handleHumanCellClick({ x: 5, y: 5 });
    await second.handleHumanCellClick({ x: 6, y: 6 });
    const { moveHistory, history } = second.getGameState();
    expect(moveHistory.slice(4).map((m) => m.type)).toEqual([
      'place_ring',
      'move_stack',
      'no_line_action',
      'no_territory_action',
    ]);
    expect(moveHistory.map((m) => m.moveNumber)).toEqual([1, 2, 3, 4, 5, 6, 7, 8]);
    expect(history.slice(-4).map((entry) => entry.moveNumber)).toEqual([5, 6, 7, 8]);
    expect(history.slice(-4).map((entry) => entry.action.moveNumber)).toEqual([5, 6, 7, 8]);

    const third = reload(second);
    await third.handleHumanCellClick({ x: 1, y: 2 });
    expect(third.getGameState().moveHistory.map((m) => m.moveNumber)).toEqual([
      1, 2, 3, 4, 5, 6, 7, 8, 9,
    ]);
  });

  it('steps through earlier moves of a loaded saved game', async () => {
    const config = {
      boardType: 'square8' as const,
      numPlayers: 2,
      playerKinds: ['human', 'human'] as Array<'human' | 'ai'>,
    };
    const first = new ClientSandboxEngine({ config, interactionHandler: handler });
    await first.handleHumanCellClick({ x: 3, y: 4 });
    await first.handleHumanCellClick({ x: 3, y: 2 });
    await first.handleHumanCellClick({ x: 5, y: 5 });
    const saved = JSON.parse(JSON.stringify(serializeGameState(first.getGameState())));

    const engine = new ClientSandboxEngine({ config, interactionHandler: handler });
    engine.initFromSerializedState(saved, ['human', 'human'], handler);
    await engine.handleHumanCellClick({ x: 5, y: 5 }); // P2 adds a ring on f3

    const views = [0, 1, 2, 5, 5].map((i) => engine.getStateAtMoveIndex(i));
    expect(views.map(stacks)).toEqual([[], ['3,4'], ['3,2'], ['3,2', '5,5'], ['3,2', '5,5']]);
    expect(engine.getStateAtMoveIndex(1)?.board.stacks.get('3,4')?.rings).toEqual([1]);
    expect(engine.getStateAtMoveIndex(5)?.board.stacks.get('5,5')?.rings).toEqual([2, 2]);
  });
});
