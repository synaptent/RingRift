import { describeDecisionAutoResolved } from '../../src/client/hooks/useBackendDiagnosticsLog';
import type { DecisionAutoResolvedMeta } from '../../src/shared/types/websocket';

function meta(overrides: Partial<DecisionAutoResolvedMeta> = {}): DecisionAutoResolvedMeta {
  return {
    choiceType: 'line_order',
    choiceKind: 'line_order',
    actingPlayerNumber: 1,
    reason: 'timeout',
    ...overrides,
  };
}

describe('describeDecisionAutoResolved', () => {
  // NOTE(owner): removing any one of the five named `case` branches in
  // src/client/hooks/useBackendDiagnosticsLog.ts:65-74 leaves every test here
  // green: the default branch (lines 75-76) turns each of these kinds into the same
  // text. Checked by deleting each case in a scratch copy; whether the cases are
  // kept for a reason is not established.
  describe('named choice kinds', () => {
    it('describes line_order', () => {
      expect(describeDecisionAutoResolved(meta({ choiceKind: 'line_order' }))).toBe(
        'Decision auto-resolved for P1: line order (reason: timeout)'
      );
    });

    it('describes line_reward', () => {
      expect(describeDecisionAutoResolved(meta({ choiceKind: 'line_reward' }))).toBe(
        'Decision auto-resolved for P1: line reward (reason: timeout)'
      );
    });

    it('describes ring_elimination', () => {
      expect(describeDecisionAutoResolved(meta({ choiceKind: 'ring_elimination' }))).toBe(
        'Decision auto-resolved for P1: ring elimination (reason: timeout)'
      );
    });

    it('describes territory_region_order', () => {
      expect(describeDecisionAutoResolved(meta({ choiceKind: 'territory_region_order' }))).toBe(
        'Decision auto-resolved for P1: territory region order (reason: timeout)'
      );
    });

    it('describes capture_direction', () => {
      expect(describeDecisionAutoResolved(meta({ choiceKind: 'capture_direction' }))).toBe(
        'Decision auto-resolved for P1: capture direction (reason: timeout)'
      );
    });
  });

  describe('unnamed choice kind', () => {
    it('describes other with no underscores unchanged', () => {
      expect(describeDecisionAutoResolved(meta({ choiceKind: 'other' }))).toBe(
        'Decision auto-resolved for P1: other (reason: timeout)'
      );
    });

    it('replaces every underscore with a space (type forces a cast)', () => {
      // DecisionChoiceKind has no member containing underscores that falls
      // through to the default branch, so the cast is needed to reach it.
      const odd = meta({ choiceKind: 'a_b_c_d' as DecisionAutoResolvedMeta['choiceKind'] });
      expect(describeDecisionAutoResolved(odd)).toBe(
        'Decision auto-resolved for P1: a b c d (reason: timeout)'
      );
    });
  });

  describe('reason', () => {
    it('prints timeout as timeout', () => {
      expect(describeDecisionAutoResolved(meta({ reason: 'timeout' }))).toBe(
        'Decision auto-resolved for P1: line order (reason: timeout)'
      );
    });

    it('replaces every underscore in a multi-underscore reason with a space (type forces a cast)', () => {
      // DecisionAutoResolveReason is 'timeout' | 'disconnected' | 'fallback',
      // none containing an underscore, so the cast is needed to reach the replace.
      const odd = meta({ reason: 'no_legal_moves_left' as DecisionAutoResolvedMeta['reason'] });
      expect(describeDecisionAutoResolved(odd)).toBe(
        'Decision auto-resolved for P1: line order (reason: no legal moves left)'
      );
    });

    it.each(['disconnected', 'fallback'] as const)('prints reason %s unchanged', (reason) => {
      expect(describeDecisionAutoResolved(meta({ reason }))).toBe(
        `Decision auto-resolved for P1: line order (reason: ${reason})`
      );
    });
  });

  describe('player label', () => {
    it('uses the acting player number', () => {
      expect(describeDecisionAutoResolved(meta({ actingPlayerNumber: 3 }))).toBe(
        'Decision auto-resolved for P3: line order (reason: timeout)'
      );
    });
  });

  describe('resolvedMoveId', () => {
    it('appends the move id when present', () => {
      expect(describeDecisionAutoResolved(meta({ resolvedMoveId: 'move-42' }))).toBe(
        'Decision auto-resolved for P1: line order (reason: timeout) (moveId: move-42)'
      );
    });

    it('omits the move part when the move id is absent', () => {
      expect(describeDecisionAutoResolved(meta())).toBe(
        'Decision auto-resolved for P1: line order (reason: timeout)'
      );
    });

    it('omits the move part when the move id is an empty string', () => {
      expect(describeDecisionAutoResolved(meta({ resolvedMoveId: '' }))).toBe(
        'Decision auto-resolved for P1: line order (reason: timeout)'
      );
    });
  });
});
