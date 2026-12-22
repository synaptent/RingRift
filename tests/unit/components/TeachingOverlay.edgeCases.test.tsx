import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import {
  TeachingOverlay,
  describeLineLengthRequirement,
  describeOverlengthLineOptions,
} from '../../../src/client/components/TeachingOverlay';

jest.mock('../../../src/client/utils/rulesUxTelemetry', () => {
  const actual = jest.requireActual('../../../src/client/utils/rulesUxTelemetry');
  return {
    ...actual,
    logRulesUxEvent: jest.fn(),
  };
});

describe('TeachingOverlay edge cases', () => {
  it('resets selected teaching step when topic changes while the overlay stays open', () => {
    const { rerender } = render(
      <TeachingOverlay
        topic="forced_elimination"
        isOpen={true}
        onClose={jest.fn()}
        boardType="square8"
        numPlayers={2}
      />
    );

    const steps = screen.getAllByTestId('teaching-related-step');
    expect(steps.length).toBeGreaterThan(0);
    fireEvent.click(steps[0]);
    expect(screen.getByTestId('teaching-step-details')).toBeInTheDocument();

    // Switch topic while remaining open -> should reset teaching-flow selection
    rerender(
      <TeachingOverlay
        topic="territory"
        isOpen={true}
        onClose={jest.fn()}
        boardType="square8"
        numPlayers={2}
      />
    );

    expect(screen.queryByTestId('teaching-step-details')).not.toBeInTheDocument();

    // Switching back to forced_elimination should NOT resurrect the stale selection
    rerender(
      <TeachingOverlay
        topic="forced_elimination"
        isOpen={true}
        onClose={jest.fn()}
        boardType="square8"
        numPlayers={2}
      />
    );

    expect(screen.queryByTestId('teaching-step-details')).not.toBeInTheDocument();
  });

  it('falls back to generic line-length copy when numPlayers is invalid or non-finite', () => {
    const nanDesc = describeLineLengthRequirement({
      boardType: 'square8',
      numPlayers: Number.NaN,
    });
    expect(nanDesc).not.toContain('NaN');
    expect(nanDesc).toContain('On 8×8 and Hex8');

    const negDesc = describeLineLengthRequirement({
      boardType: 'square8',
      numPlayers: -2,
    });
    expect(negDesc).not.toContain('-2 players');
    expect(negDesc).toContain('On 8×8 and Hex8');

    const overlengthNan = describeOverlengthLineOptions({
      boardType: 'square8',
      numPlayers: Number.NaN,
    });
    expect(overlengthNan).toContain('required length');
  });
});
