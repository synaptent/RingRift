/**
 * When one move forms two lines and the first is processed with a ring reward
 * owed, the player pays before choosing the next line.
 *
 * processTurn used to offer a line_order decision here while getValidMoves
 * listed only the payment; applying the decision's option threw, so hosted
 * games rejected the move that formed the lines (3-4 player games).
 */
import {
  getValidMoves,
  processTurn,
} from '../../src/shared/engine/orchestration/turnOrchestrator';
import { deserializeGameState } from '../../src/shared/engine/contracts/serialization';
import fixture from '../fixtures/line-order-payment-owed-square8-3p.json';

describe('line reward owed with a second line pending', () => {
  it('asks for the payment first, and every offered option is legal', () => {
    const state = deserializeGameState(fixture.serialized as any);
    const lineMoves = getValidMoves(state).filter((m) => m.type === 'process_line');
    expect(lineMoves.length).toBe(2);

    const move = { ...lineMoves[0], moveNumber: state.moveHistory.length + 1 };
    const r1 = processTurn(state, move);
    const next = { ...r1.nextState, moveHistory: [...state.moveHistory, move] };
    expect(next.pendingLineRewardElimination).toBe(true);

    expect(r1.pendingDecision?.type).toBe('line_elimination_required');
    const legalTypes = new Set(getValidMoves(next).map((m) => m.type));
    const options = r1.pendingDecision?.options ?? [];
    expect(options.length).toBeGreaterThan(0);
    for (const o of options) expect(legalTypes.has(o.type)).toBe(true);

    // Paying works, and then the second line is offered.
    const pay = { ...options[0], moveNumber: next.moveHistory.length + 1 };
    const r2 = processTurn(next, pay);
    expect(r2.pendingDecision?.type).toBe('line_order');
  });
});
