import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../src/client/sandbox/ClientSandboxEngine';

const handler: SandboxInteractionHandler = {
  async requestChoice() {
    throw new Error('Unexpected choice');
  },
};
const cell = { x: 3, y: 4 };
const engine = () =>
  new ClientSandboxEngine({
    config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler: handler,
  });

function reload(original: ClientSandboxEngine) {
  const next = engine();
  const saved = JSON.parse(JSON.stringify(original.getSerializedState()));
  next.initFromSerializedState(saved, ['human', 'human'], handler);
  return next;
}

async function placedOnScenario() {
  const original = engine();
  const start = original.getSerializedState();
  start.board.stacks['0,0'] = {
    position: { x: 0, y: 0 },
    rings: [2],
    controllingPlayer: 2,
    capHeight: 1,
    stackHeight: 1,
  };
  start.players[1].ringsInHand--;
  original.initFromSerializedState(start, ['human', 'human'], handler);
  await original.handleHumanCellClick(cell);
  expect(original.getGameState().currentPhase).toBe('movement');
  return original;
}

describe('history of a saved position with a custom opening', () => {
  it('keeps the opponent stack if the player clicks the placed ring again after reload', async () => {
    const loaded = reload(await placedOnScenario());
    expect(loaded.getGameState().board.stacks.get('0,0')?.rings).toEqual([2]);
    await loaded.handleHumanCellClick(cell);
    expect(loaded.getGameState().board.stacks.get('0,0')?.rings).toEqual([2]);
    expect(loaded.getGameState().players[1].ringsInHand).toBe(17);
  });

  it('never offers an invented empty opening to history or Undo', async () => {
    const original = await placedOnScenario();
    expect(original.getStateAtMoveIndex(0)?.board.stacks.get('0,0')?.rings).toEqual([2]);
    const loaded = reload(original);
    expect(loaded.getStateAtMoveIndex(0)).toBeNull();
    expect(loaded.canAdjustPlacement(cell)).toBe(false);
    expect(loaded.getStateAtMoveIndex(1)?.board.stacks.get('0,0')?.rings).toEqual([2]);
  });

  it('can play on without reviving a false history and load a different game afterward', async () => {
    const loaded = reload(await placedOnScenario());
    await loaded.handleHumanCellClick({ x: 3, y: 2 });
    const after = loaded.getGameState();
    expect(after.currentPlayer).toBe(2);
    expect(after.board.stacks.get('0,0')?.rings).toEqual([2]);
    expect(after.board.stacks.get('3,2')?.rings).toEqual([1]);
    expect(loaded.getStateAtMoveIndex(0)).toBeNull();
    expect(loaded.getStateAtMoveIndex(1)).toBeNull();

    const other = engine();
    await other.handleHumanCellClick(cell);
    loaded.initFromSerializedState(other.getSerializedState(), ['human', 'human'], handler);
    expect(loaded.canAdjustPlacement(cell)).toBe(true);
    expect(loaded.getStateAtMoveIndex(0)?.board.stacks.size).toBe(0);
  });

  it('retains a valid opening when a clock ended the game without another move', async () => {
    const original = engine();
    await original.handleHumanCellClick(cell);
    await original.handleHumanCellClick({ x: 3, y: 2 });
    expect(original.forfeitOnTime(2)).toBe(true);
    const loaded = reload(original);
    expect(loaded.getStateAtMoveIndex(1)?.board.stacks.get('3,4')?.rings).toEqual([1]);
    expect(loaded.getGameState().gameStatus).toBe('completed');
  });

  it('still checks the pieces when the clock ran out', async () => {
    const original = await placedOnScenario();
    expect(original.forfeitOnTime(1)).toBe(true);
    const loaded = reload(original);
    expect(loaded.getGameState().board.stacks.get('0,0')?.rings).toEqual([2]);
    expect(loaded.getStateAtMoveIndex(0)).toBeNull();
  });

  it('keeps ordinary placement edits when reconstruction agrees', async () => {
    const original = engine();
    await original.handleHumanCellClick(cell);
    const loaded = reload(original);
    expect(loaded.getStateAtMoveIndex(0)?.board.stacks.size).toBe(0);
    expect(loaded.canAdjustPlacement(cell)).toBe(true);
    await loaded.handleHumanCellClick(cell);
    expect(loaded.getGameState().board.stacks.get('3,4')?.rings).toEqual([1, 1]);
    expect(loaded.getGameState().moveHistory).toHaveLength(1);
  });
});
