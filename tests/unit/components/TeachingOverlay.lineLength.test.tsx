/**
 * Line-length copy in the teaching overlay (survey item D7).
 *
 * The required line length comes from rulesConfig (RR-CANON-R120): 4 for
 * 2-player square8/hex8, 3 for 3–4 players there, and 4 on square19/hexagonal.
 */
import React from 'react';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  TeachingOverlay,
  describeLineLengthRequirement,
  describeOverlengthLineOptions,
  getTeachingContent,
} from '../../../src/client/components/TeachingOverlay';

jest.mock('../../../src/client/utils/rulesUxTelemetry', () => {
  const actual = jest.requireActual('../../../src/client/utils/rulesUxTelemetry');
  return {
    ...actual,
    logRulesUxEvent: jest.fn().mockResolvedValue(undefined),
    newTeachingFlowId: jest.fn(() => 'test-flow-id'),
  };
});

describe('line length teaching copy', () => {
  it('states 4 for 2-player and 3 for 3-player square8', () => {
    expect(describeLineLengthRequirement({ boardType: 'square8', numPlayers: 2 })).toMatch(
      /4 or more of your markers/
    );
    expect(describeLineLengthRequirement({ boardType: 'square8', numPlayers: 3 })).toMatch(
      /3 or more of your markers/
    );
    expect(describeLineLengthRequirement({ boardType: 'hexagonal', numPlayers: 3 })).toMatch(
      /4 or more of your markers/
    );
    expect(describeOverlengthLineOptions({ boardType: 'square8', numPlayers: 3 })).toMatch(
      /longer than 3 gives you a choice/
    );
  });

  it('lists the per-board values when the game is unknown, never 5+/6+', () => {
    const generic = describeLineLengthRequirement();
    expect(generic).toMatch(
      /4 or more of your markers with two players, and 3 or more with three or four/
    );
    expect(generic).not.toMatch(/5\+|6\+/);
    for (const topic of ['line_bonus', 'line_territory_order'] as const) {
      for (const tip of getTeachingContent(topic).tips) {
        expect(tip).not.toMatch(/5\+|6\+|7\+/);
      }
    }
  });

  it('renders the actual length for the given board and player count', () => {
    const { unmount } = render(
      <TeachingOverlay
        topic="line_bonus"
        isOpen={true}
        onClose={() => {}}
        boardType="square8"
        numPlayers={2}
      />
    );
    expect(screen.getByRole('dialog')).toHaveTextContent(/4 or more of your markers/);
    unmount();

    render(
      <TeachingOverlay
        topic="line_bonus"
        isOpen={true}
        onClose={() => {}}
        boardType="square8"
        numPlayers={3}
      />
    );
    const dialog = screen.getByRole('dialog');
    expect(dialog).toHaveTextContent(/3 or more of your markers/);
    expect(dialog).not.toHaveTextContent(/5\+/);
  });
});
