import { AIEngine } from '../../src/server/game/ai/AIEngine';
import { BoardManager } from '../../src/server/game/BoardManager';
import { RuleEngine } from '../../src/server/game/RuleEngine';
import { getValidMoves, processTurn } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { edgesForRules } from '../../src/shared/engine/joinedEdges';
import { addMarker, addStack, createTestGameState } from '../utils/fixtures';

describe.each([
  ['standard', 'square8', {}],
  ['hex', 'hex8', {}],
  ['either ring', 'square8', { leaveRing: 'either' }],
  ['joined sides', 'square8', { boardEdges: 'joined' }],
  ['joined corners', 'square8', { boardEdges: 'joined', territoryJoins: 'corners' }],
] as const)('RuleEngine line decisions on %s', (_, boardType, rulesOptions) => {
  const engine = new RuleEngine(new BoardManager(boardType), boardType);
  const cell = (x: number, y: number) => (boardType === 'hex8' ? { x, y, z: -x - y } : { x, y });

  function lineState(length: number) {
    const state = createTestGameState({
      boardType,
      rulesOptions,
      currentPlayer: 1,
      currentPhase: 'line_processing',
    });
    const { board } = state;
    Object.assign(board, edgesForRules(boardType, rulesOptions));
    for (let i = 0; i < length; i++) {
      addMarker(board, cell(board.edges ? (6 + i) % 8 : i, 0), 1);
    }
    addStack(board, cell(0, 1), 1, 2);
    addStack(board, cell(0, 2), 1);
    addStack(board, cell(0, 3), 2);
    return state;
  }

  it('offers only the one-ring payment until it is paid, even with another line', () => {
    const state = lineState(4);
    state.pendingLineRewardElimination = true;
    const payments = getValidMoves(state);
    expect(payments.map((m) => m.to)).toEqual([cell(0, 1), cell(0, 2)]);
    expect(engine.getValidMoves(state)).toMatchObject(
      payments.map(({ to }) => ({
        type: 'eliminate_rings_from_stack',
        to,
        eliminationContext: 'line',
        eliminatedRings: [{ player: 1, count: 1 }],
      }))
    );
    for (const move of payments) expect(engine.validateMove(move, state)).toBe(true);
    const first = payments[0];
    expect(engine.validateMove({ ...first, to: cell(0, 3) }, state)).toBe(false);
    expect(
      engine.validateMove({ ...first, eliminatedRings: [{ player: 1, count: 2 }] }, state)
    ).toBe(false);
    expect(engine.validateMove({ ...first, eliminationContext: 'territory' }, state)).toBe(false);
    expect(engine.validateMove(first, { ...state, pendingLineRewardElimination: false })).toBe(
      false
    );
  });

  it('accepts a pending line payment even when no lines remain', () => {
    const state = lineState(0);
    state.pendingLineRewardElimination = true;
    const [payment] = getValidMoves(state);
    expect(engine.validateMove(payment, state)).toBe(true);
    expect(engine.getValidMoves(state)).toHaveLength(2);
  });

  it('lets the local AI pay one ring after the last line is collapsed', () => {
    const state = lineState(4);
    const [collapse] = getValidMoves(state);
    const pending = processTurn(state, collapse).nextState;
    expect(pending.pendingLineRewardElimination).toBe(true);
    const payment = new AIEngine().getLocalFallbackMove(1, pending, () => 0);
    if (!payment) throw new Error('Missing line payment');
    expect(engine.validateMove(payment, pending)).toBe(true);
    const paid = processTurn(pending, payment).nextState;
    expect(paid.totalRingsEliminated).toBe(pending.totalRingsEliminated + 1);
    expect(paid.pendingLineRewardElimination).toBeFalsy();
  });

  it('uses current markers for a long line and preserves both free segments', () => {
    const state = lineState(5);
    const [other] = getValidMoves(lineState(4));
    state.board.formedLines = other.formedLines ?? [];
    const moves = engine.getValidMoves(state);
    expect(moves.map((m) => m.type)).toEqual(Array(3).fill('choose_line_option'));
    expect(moves.map((m) => m.collapsedMarkers?.length).sort()).toEqual([4, 4, 5]);
    const segments = moves.filter((m) => m.collapsedMarkers?.length === 4);
    expect(segments[0].collapsedMarkers).not.toEqual(segments[1].collapsedMarkers);
    expect(moves.every((m) => engine.validateMove(m, state))).toBe(true);
    expect(engine.validateMove(other, state)).toBe(false);
  });

  it('accepts a legal exact line in either traversal order', () => {
    const state = lineState(4);
    const [move] = getValidMoves(state);
    const line = move.formedLines?.[0];
    if (!line) throw new Error('Missing exact line');
    const reversed = { ...line, positions: [...line.positions].reverse() };
    expect(engine.validateMove({ ...move, formedLines: [reversed] }, state)).toBe(true);
    expect(engine.validateMove({ ...move, formedLines: [{ ...reversed, player: 2 }] }, state)).toBe(
      false
    );
  });
});
