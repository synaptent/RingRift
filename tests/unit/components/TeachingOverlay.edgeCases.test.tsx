import {
  describeLineLengthRequirement,
  describeOverlengthLineOptions,
} from '../../../src/client/components/TeachingOverlay';

describe('TeachingOverlay edge cases', () => {
  it('falls back to generic line-length copy when numPlayers is invalid or non-finite', () => {
    const nanDesc = describeLineLengthRequirement({
      boardType: 'square8',
      numPlayers: Number.NaN,
    });
    expect(nanDesc).not.toContain('NaN');
    expect(nanDesc).toContain('On the small boards');

    const negDesc = describeLineLengthRequirement({
      boardType: 'square8',
      numPlayers: -2,
    });
    expect(negDesc).not.toContain('-2 players');
    expect(negDesc).toContain('On the small boards');

    const overlengthNan = describeOverlengthLineOptions({
      boardType: 'square8',
      numPlayers: Number.NaN,
    });
    expect(overlengthNan).toContain('the length it needs');
  });
});
