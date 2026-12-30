import { AIEngine } from '../../../src/server/game/ai/AIEngine';
import { edgesForRules } from '../../../src/shared/engine/joinedEdges';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../../../src/shared/engine/serviceMove';
import { positionToString, type GameState, type Move } from '../../../src/shared/types/game';
import { addStack, createTestGameState } from '../../utils/fixtures';

function play(state: GameState, move: Move) {
  const { nextState } = processTurn(state, move);
  return { ...nextState, moveHistory: [...state.moveHistory, move] };
}

describe.each([
  ['square', 'square8', {}],
  ['hex', 'hex8', {}],
  ['either ring', 'square8', { leaveRing: 'either' }],
  ['joined sides', 'square8', { boardEdges: 'joined' }],
  ['joined corners', 'square8', { boardEdges: 'joined', territoryJoins: 'corners' }],
] as const)('explicit AI fallback on %s', (_, boardType, rulesOptions) => {
  const cell = (x: number, y: number) => (boardType === 'hex8' ? { x, y, z: -x - y } : { x, y });

  function start() {
    const state = createTestGameState({
      boardType,
      rulesOptions,
      currentPlayer: 1,
      currentPhase: 'movement',
    });
    Object.assign(state.board, edgesForRules(boardType, rulesOptions));
    return state;
  }

  it('takes an optional jump only with the stack that just moved', () => {
    const state = start();
    const x = boardType === 'hex8' ? -2 : 0;
    // A second attacker at the left also has a geometrically possible jump.
    addStack(state.board, cell(x, 0), 1);
    addStack(state.board, cell(x + 1, 0), 2);
    addStack(state.board, cell(x, 2), 1);
    addStack(state.board, cell(x + 2, 2), 2);
    const slide = getValidMoves(state).find(
      (m) => m.type === 'move_stack' && m.from?.y === 2 && m.to.x === x + 1 && m.to.y === 2
    );
    if (!slide) throw new Error('Missing setup slide');
    const next = play(state, slide);
    expect(next.currentPhase).toBe('capture');
    const legal = getValidMoves(next);
    expect(legal.some((m) => m.type === 'skip_capture')).toBe(true);
    const move = new AIEngine().getLocalFallbackMove(1, next, () => 0);
    if (!move) throw new Error('Missing optional capture');
    expect(move.from).toEqual(slide.to);
    expect(legal.map(moveMatchKey)).toContain(moveMatchKey(move));
    expect(play(next, move).board.stacks.has(positionToString(slide.to))).toBe(false);
  });

  it('resumes a required jump from the last landing in an older save', () => {
    const state = start();
    addStack(state.board, cell(0, 0), 1);
    addStack(state.board, cell(1, 0), 2);
    addStack(state.board, cell(3, 0), 2);
    const jump = getValidMoves(state).find(
      (m) => m.type === 'overtaking_capture' && m.to.x === 2 && m.to.y === 0
    );
    if (!jump) throw new Error('Missing setup jump');
    const next = play(state, jump);
    expect(next.currentPhase).toBe('chain_capture');
    delete next.chainCapturePosition;
    const move = new AIEngine().getLocalFallbackMove(1, next, () => 0);
    if (!move) throw new Error('Missing continuation');
    expect(move.type).toBe('continue_capture_segment');
    expect(move.from).toEqual(jump.to);
    expect(getValidMoves(next).map(moveMatchKey)).toContain(moveMatchKey(move));
  });

  it('keeps a legacy placement binding without mutating the save', () => {
    const state = start();
    addStack(state.board, cell(0, 0), 1);
    const to = cell(2, 1);
    addStack(state.board, to, 1);
    state.moveHistory.push({
      id: 'placement',
      type: 'place_ring',
      player: 1,
      to,
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    });
    expect(new AIEngine().getLocalFallbackMove(1, state, () => 0)?.from).toEqual(to);
    expect(state.mustMoveFromStackKey).toBeUndefined();
  });
});

it.each([
  { boardEdges: 'joined' },
  { boardEdges: 'joined', territoryJoins: 'corners' },
  { leaveRing: 'either' },
] as const)('preserves all movement choices for %j', (rulesOptions) => {
  const state = createTestGameState({ rulesOptions, currentPlayer: 1, currentPhase: 'movement' });
  Object.assign(state.board, edgesForRules('square8', rulesOptions));
  addStack(state.board, { x: 0, y: 0 }, 1, 2);
  const stack = state.board.stacks.get('0,0');
  if (!stack) throw new Error('Missing stack');
  stack.rings = [1, 2];
  stack.capHeight = 1;
  const legal = getValidMoves(state);
  const engine = new AIEngine();
  const selected = legal.map((_, i) => {
    const move = engine.getLocalFallbackMove(1, state, () => (i + 0.5) / legal.length);
    if (!move) throw new Error('Missing movement option');
    return moveMatchKey(move);
  });
  expect(selected.sort()).toEqual(legal.map(moveMatchKey).sort());
});

it.each([
  ['ring_placement', true, true],
  ['ring_placement', false, false],
  ['movement', true, false],
] as const)(
  'uses the host swap gate in %s with enabled=%s',
  async (currentPhase, swapRuleEnabled, offer) => {
    const engine = new AIEngine();
    const state = createTestGameState({
      currentPlayer: 2,
      currentPhase,
      rulesOptions: { swapRuleEnabled },
    });
    const to = { x: 3, y: 3 };
    addStack(state.board, to, 1, 2);
    state.moveHistory.push({
      id: 'opening',
      type: 'move_stack',
      player: 1,
      from: { x: 1, y: 3 },
      to,
      timestamp: new Date(0),
      thinkTime: 0,
      moveNumber: 1,
    });
    engine.createAIFromProfile(2, { difficulty: 2, mode: 'local_heuristic' }, state.id);
    const select = jest.spyOn(engine, 'chooseLocalMoveFromCandidates');
    const regular = await engine.getAIMoveWithTelemetry(2, state, () => 0);
    const fallback = engine.getLocalFallbackMove(2, state, () => 0);
    const candidates = select.mock.calls[0][2];
    expect(candidates.some((m) => m.type === 'swap_sides')).toBe(offer);
    expect(fallback?.type).toBe(regular.move?.type);
    // In movement the lone legal action is no_movement_action.
    if (currentPhase === 'movement') expect(regular.telemetry.source).toBe('single_legal_move');
  }
);
