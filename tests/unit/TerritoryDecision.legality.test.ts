import {
  getValidMoves,
  processTurn,
  processTurnAsync,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import { validateMoveWithFSM } from '../../src/shared/engine/fsm/FSMAdapter';
import { reconstructStateAtMove } from '../../src/shared/engine/replayHelpers';
import type { GameRecord } from '../../src/shared/types/gameRecord';
import archive from '../fixtures/hosted-lps-712.json';
import type { GameState, Move } from '../../src/shared/types/game';
import { addMarker, addStack, createTestGameState } from '../utils/fixtures';

function twoCorners() {
  const state = createTestGameState({
    currentPhase: 'territory_processing',
    currentPlayer: 1,
    gameStatus: 'active',
  });
  for (const [x, y] of [
    [0, 0],
    [7, 7],
    [2, 3],
  ])
    addStack(state.board, { x, y }, 2);
  addStack(state.board, { x: 3, y: 3 }, 1, 2);
  addStack(state.board, { x: 4, y: 4 }, 1);
  state.players.forEach((p) => (p.ringsInHand = 15));
  for (const [x, y] of [
    [1, 0],
    [0, 1],
    [7, 6],
    [6, 7],
  ])
    addMarker(state.board, { x, y }, 2);
  const options = getValidMoves(state);
  const claims = options.filter((m) => m.type === 'choose_territory_option');
  expect(claims).toHaveLength(2);
  const [first, second] = claims;
  const skip = options.find((m) => m.type === 'skip_territory_processing')!;
  const none: Move = { ...skip, type: 'no_territory_action' };
  const pending = step(state, first);
  const pay = getValidMoves(pending).find((m) => m.to.x === 3)!;
  return { state, first, second, skip, none, pending, pay };
}

function step(state: GameState, move: Move) {
  const next = processTurn(state, move).nextState;
  return { ...next, moveHistory: [...state.moveHistory, move] };
}

function rejects(state: GameState, move: Move) {
  const before = [state.board.collapsedSpaces.size, state.totalRingsEliminated];
  expect(() => processTurn(state, move)).toThrow(/territory/i);
  expect(validateMoveWithFSM(state, move).valid).toBe(false);
  expect([state.board.collapsedSpaces.size, state.totalRingsEliminated]).toEqual(before);
}

describe('R075, R143–145 territory choices', () => {
  it('processes two real regions, each with a separate full cap payment', () => {
    const { pay, pending, second } = twoCorners();
    expect(pay.eliminatedRings).toEqual([{ player: 1, count: 2 }]);
    expect(pending.players[0].territorySpaces).toBe(3);
    const after = step(pending, pay);
    expect(after.board.stacks.has('3,3')).toBe(false);
    expect(getValidMoves(after).map((m) => m.type)).toEqual([
      'choose_territory_option',
      'skip_territory_processing',
    ]);
    const last = step(after, second);
    const payments = getValidMoves(last);
    expect(payments).toHaveLength(1);
    const end = step(last, payments[0]);
    expect(end.players[0]).toMatchObject({ eliminatedRings: 5, territorySpaces: 6 });
    expect(end.currentPlayer).toBe(2);
  });
  it('resolves inline delegated payments before the host appends the turn', async () => {
    const { state, first } = twoCorners();
    const types: string[] = [];
    const result = await processTurnAsync(state, first, {
      resolveDecision: async (d) => {
        types.push(d.type);
        expect(types.length).toBeLessThan(5);
        return d.options[0];
      },
    });
    expect(types).toEqual(['elimination_target', 'region_order', 'elimination_target']);
    expect(result.nextState.players[0]).toMatchObject({ eliminatedRings: 5, territorySpaces: 6 });
  });
  it('rejects a previously closed region when its border is gone', () => {
    const { state, first } = twoCorners();
    state.board.markers.clear();
    rejects(state, first);
  });
  it('rejects a real region extended by one extra cell', () => {
    const { state, first } = twoCorners();
    const region = first.disconnectedRegions![0];
    rejects(state, {
      ...first,
      disconnectedRegions: [{ ...region, spaces: [...region.spaces, { x: 2, y: 3 }] }],
    });
  });
  it('rejects a missing region, duplicates and a mismatched representative', () => {
    const { state, first, second } = twoCorners();
    rejects(state, { ...first, disconnectedRegions: [] });
    rejects(state, {
      ...first,
      disconnectedRegions: [...first.disconnectedRegions!, ...first.disconnectedRegions!],
    });
    rejects(state, { ...first, to: second.to });
  });
  it('distinguishes a voluntary skip and a forced no-action', () => {
    const { state, none, skip } = twoCorners();
    rejects(state, none);
    expect(() => processTurn(state, skip)).not.toThrow();
    state.board.markers.clear();
    rejects(state, skip);
    expect(() => processTurn(state, none)).not.toThrow();
  });
  it('does not invent a payment or let a player skip one', () => {
    const { state, pending, second, pay, skip, none } = twoCorners();
    rejects(state, pay);
    for (const move of [second, skip, none]) rejects(pending, move);
  });
  it('rejects the wrong stack, player, context or price', () => {
    const { pending, pay } = twoCorners();
    rejects(pending, { ...pay, to: { x: 2, y: 3 } });
    rejects(pending, { ...pay, eliminationContext: 'line' });
    rejects(pending, { ...pay, eliminatedRings: [{ player: 1, count: 1 }] });
    rejects(pending, { ...pay, eliminatedRings: [{ player: 2, count: 2 }] });
  });
  it('only accepts a buried-ring extraction for a recovery region', () => {
    const { state, first } = twoCorners();
    state.moveHistory = [{ ...first, type: 'recovery_slide' }];
    state.board.stacks.delete('4,4');
    const buried = state.board.stacks.get('3,3')!;
    Object.assign(buried, { rings: [2, 1], controllingPlayer: 2, capHeight: 1 });
    const pending = step(state, first);
    const [pay] = getValidMoves(pending);
    expect(pay.eliminationContext).toBe('recovery');
    rejects(pending, { ...pay, eliminationContext: 'territory' });
    expect(step(pending, pay).board.stacks.get('3,3')?.rings).toEqual([2]);
  });
});

it('offers recovery territory inline at archived action 139, exactly as on replay', async () => {
  const record = archive as unknown as GameRecord;
  const pre = reconstructStateAtMove(record, 136);
  const slide = { ...record.moves[136], id: 'slide', timestamp: new Date(0), thinkTime: 0 } as Move;
  const asked: string[] = [];
  const result = await processTurnAsync(pre, slide, {
    resolveDecision: async (d) => {
      asked.push(d.type);
      if (d.type === 'no_line_action_required')
        return { ...slide, type: 'no_line_action', moveNumber: 138, to: { x: 0, y: 0 } };
      expect(d.type).toBe('region_order');
      expect(d.options.filter((m) => m.type === 'choose_territory_option')).toHaveLength(6);
      return d.options.find((m) => m.type === 'skip_territory_processing')!;
    },
  });
  expect(asked).toEqual(['no_line_action_required', 'region_order']);
  expect(result.nextState.moveHistory).toEqual(pre.moveHistory);
  expect(result.nextState.currentPlayer).toBe(1);
  expect(() => reconstructStateAtMove(record, 139)).toThrow(/139.*territory/);
});

it('awards exactly the same cells to P with either historical region label', () => {
  const { state, first } = twoCorners();
  const region = first.disconnectedRegions![0];
  expect(region.controllingPlayer).toBe(2);
  for (const controllingPlayer of [0, 1, 2, 3]) {
    const move = { ...first, disconnectedRegions: [{ ...region, controllingPlayer }] };
    if (controllingPlayer === 1 || controllingPlayer === 2) {
      expect([...step(state, move).board.collapsedSpaces.values()]).toEqual([1, 1, 1]);
    } else rejects(state, move);
  }
});
