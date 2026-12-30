import {
  checkReviewActions,
  reviewActionRevision,
  sameReviewPosition,
} from '../../../src/client/services/gameReview';
import { enumerateTerritoryEliminationMoves } from '../../../src/shared/engine/territoryDecisionHelpers';
import type { Move } from '../../../src/shared/types/game';
import { addStack, createTestGameState } from '../../utils/fixtures';

describe('stack payment revisions', () => {
  // R122 costs one ring even on a tall cap. R145 takes that whole cap.
  const before = createTestGameState({ currentPlayer: 1 });
  addStack(before.board, { x: 3, y: 2 }, 1, 3);
  const [line] = enumerateTerritoryEliminationMoves(before, 1, { eliminationContext: 'line' });
  const [territory] = enumerateTerritoryEliminationMoves(before, 1, {
    eliminationContext: 'territory',
  });
  const territoryCost = [{ player: 1, count: 3 }];
  const room = { ...before, gameStatus: 'completed' as const, moveHistory: [line] };
  const refresh = (change: Partial<Move>) => [{ ...line, ...change }];

  it('accepts both actual costs and preserves review on a timestamp-only refresh', () => {
    expect(line.eliminatedRings).toEqual([{ player: 1, count: 1 }]);
    expect(territory.eliminatedRings).toEqual(territoryCost);
    expect(line.to).toEqual(territory.to);
    const changed = refresh({
      timestamp: new Date(0),
      id: 'refreshed',
      eliminatedRings: [{ count: 1, player: 1 }],
    });
    expect(reviewActionRevision(changed)).toEqual(reviewActionRevision([line]));
    expect(sameReviewPosition(room, { ...room, moveHistory: changed })).toBe(true);
    expect(() => checkReviewActions([line], changed)).not.toThrow();
    expect(() => checkReviewActions([territory], [territory])).not.toThrow();
  });

  it.each<[string, Partial<Move>]>([
    ['amount', { eliminatedRings: territoryCost }],
    ['payer', { eliminatedRings: [{ player: 2, count: 1 }] }],
    ['context', { eliminationContext: 'territory' }],
    ['empty payment', { eliminatedRings: [] }],
  ])('invalidates a cached review on a corrected %s', (_, change) => {
    const next = refresh(change);
    expect(reviewActionRevision(next)).not.toEqual(reviewActionRevision([line]));
    expect(sameReviewPosition(room, { ...room, moveHistory: next })).toBe(false);
  });

  it('rejects explicit disagreements on retry in either direction', () => {
    for (const changed of [
      refresh({ eliminatedRings: territoryCost }),
      refresh({ eliminatedRings: [{ player: 2, count: 1 }] }),
      refresh({ eliminationContext: 'territory' }),
    ]) {
      expect(() => checkReviewActions([line], changed)).toThrow(/move 1\b/i);
      expect(() => checkReviewActions(changed, [line])).toThrow(/move 1\b/i);
    }
  });

  it('checks shared fields even when the saved record omits other details', () => {
    const costOnly = { ...territory };
    delete costOnly.eliminationContext;
    delete costOnly.eliminationFromStack;
    const contextOnly = { ...territory };
    delete contextOnly.eliminatedRings;
    delete contextOnly.eliminationFromStack;
    for (const saved of [costOnly, contextOnly]) {
      expect(() => checkReviewActions([territory], [saved])).not.toThrow();
      expect(() => checkReviewActions([line], [saved])).toThrow(/move 1\b/i);
    }
  });

  it('rechecks changed cap geometry even on the same chosen square', () => {
    const next = refresh({
      eliminationFromStack: { position: line.to, capHeight: 2, totalHeight: 3 },
    });
    expect(sameReviewPosition(room, { ...room, moveHistory: next })).toBe(false);
    expect(reviewActionRevision(next)).not.toEqual(reviewActionRevision([line]));
  });

  it('rechecks newly supplied details but accepts omissions in older recordings', () => {
    const legacy = { ...line };
    delete legacy.eliminatedRings;
    delete legacy.eliminationFromStack;
    delete legacy.eliminationContext;
    expect(() => checkReviewActions([line], [legacy])).not.toThrow();
    expect(() => checkReviewActions([legacy], [territory])).not.toThrow();
    expect(sameReviewPosition({ ...room, moveHistory: [legacy] }, room)).toBe(false);
    expect(reviewActionRevision([legacy])).not.toEqual(reviewActionRevision([line]));
  });
});
