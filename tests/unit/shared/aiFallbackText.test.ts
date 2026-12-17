import { describeAiFallback, toAIFallbackMeta } from '../../../src/shared/utils/aiFallbackText';

describe('AI fallback notice', () => {
  it('builds a notice only when the latest AI move used a fallback', () => {
    expect(
      toAIFallbackMeta({
        playerNumber: 2,
        aiTier: 8,
        fallbackUsed: true,
        fallbackReason: 'timeout',
      })
    ).toEqual({ playerNumber: 2, aiTier: 8, reason: 'timeout' });
    expect(
      toAIFallbackMeta({ playerNumber: 2, aiTier: 8, fallbackUsed: false, fallbackReason: null })
    ).toBeNull();
    expect(toAIFallbackMeta(null)).toBeNull();
  });

  it('words known and unknown reasons for players', () => {
    expect(describeAiFallback(8, 'requested_neural_net_unavailable')).toBe(
      'The level 8 AI is playing without its full engine (its neural network could not be loaded), ' +
        'so it is weaker than that level should be.'
    );
    expect(describeAiFallback(5, 'no_move_from_service')).toContain('(no move from service)');
  });
});
