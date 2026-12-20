import type { Move } from '../../src/shared/types/game';
import {
  classifyDecisionSurface,
  mapPhaseToTimeoutPhase,
  selectTimeoutMove,
} from '../../src/server/game/decisionTimeoutPolicy';

const capture = (id: string, x: number): Move => ({
  id,
  type: 'continue_capture_segment',
  player: 1,
  from: { x: 0, y: 0 },
  to: { x, y: 2 },
  timestamp: new Date(0),
  thinkTime: 0,
  moveNumber: 1,
});
it('selects by canonical geometry before ID, independent of input order', () => {
  const a = capture('a', 8),
    b = capture('b', 2),
    c = capture('c', 2);
  for (const candidates of [
    [a, b, c],
    [b, c, a],
    [c, b, a],
  ]) {
    expect(selectTimeoutMove(Object.freeze(candidates), ['continue_capture_segment'])).toBe(b);
  }
  expect(selectTimeoutMove([a], ['choose_line_option'])).toBeUndefined();
  expect(selectTimeoutMove([], ['continue_capture_segment'])).toBeUndefined();
});
it('retains the first canonical move on a complete tie', () => {
  const first = capture('same', 3);
  expect(selectTimeoutMove([first, capture('same', 3)], ['continue_capture_segment'])).toBe(first);
});
it('preserves the priority of line and territory choices and eligibility of skips', () => {
  expect(
    classifyDecisionSurface('line_processing', [
      { type: 'choose_line_option' },
      { type: 'process_line' },
    ])?.candidateTypes
  ).toEqual(['process_line']);
  expect(
    classifyDecisionSurface('territory_processing', [{ type: 'skip_territory_processing' }])
  ).toBeNull();
  expect(
    classifyDecisionSurface('territory_processing', [
      { type: 'eliminate_rings_from_stack' },
      { type: 'choose_territory_option' },
    ])?.candidateTypes
  ).toEqual(['choose_territory_option', 'skip_territory_processing']);
  expect(mapPhaseToTimeoutPhase('movement')).toBeNull();
  expect(mapPhaseToTimeoutPhase('chain_capture')).toBe('chain_capture');
});
