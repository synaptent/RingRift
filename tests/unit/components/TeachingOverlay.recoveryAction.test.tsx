import { render, screen, fireEvent } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  TeachingOverlay,
  getTeachingTopicForMove,
  useTeachingOverlay,
  TEACHING_TOPICS,
  parseTeachingTopic,
} from '../../../src/client/components/TeachingOverlay';
import type { Move } from '../../../src/shared/types/game';

// Mock telemetry to avoid side effects
jest.mock('../../../src/client/utils/rulesUxTelemetry', () => {
  const actual = jest.requireActual('../../../src/client/utils/rulesUxTelemetry');
  return {
    ...actual,
    logRulesUxEvent: jest.fn().mockResolvedValue(undefined),
    newTeachingFlowId: jest.fn(() => 'test-flow-id'),
  };
});

describe('TeachingOverlay - Recovery Action Topic', () => {
  const onClose = jest.fn();

  beforeEach(() => {
    onClose.mockClear();
  });

  it('explains skipping placement when no marker can slide', () => {
    render(
      <TeachingOverlay topic="recovery_action" isOpen={true} onClose={onClose} position="center" />
    );

    expect(
      screen.getByText(/if no marker can slide, skipping placement leaves you without a move/i)
    ).toBeVisible();
  });

  it('closes on close button click', () => {
    render(
      <TeachingOverlay topic="recovery_action" isOpen={true} onClose={onClose} position="center" />
    );

    fireEvent.click(screen.getByRole('button', { name: /close/i }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});

describe('getTeachingTopicForMove - Recovery actions', () => {
  it('returns recovery_action for recovery_slide move type', () => {
    const move = {
      type: 'recovery_slide',
    } as Move;

    expect(getTeachingTopicForMove(move)).toBe('recovery_action');
  });

  it('returns recovery_action for skip_recovery move type', () => {
    const move = {
      type: 'skip_recovery',
    } as Move;

    expect(getTeachingTopicForMove(move)).toBe('recovery_action');
  });
});

describe('TEACHING_TOPICS constant', () => {
  it('includes recovery_action in the list of teaching topics', () => {
    expect(TEACHING_TOPICS).toContain('recovery_action');
  });

  it('has 13 total teaching topics', () => {
    // ring_placement, stack_movement, capturing, chain_capture, line_bonus,
    // line_territory_order, territory, active_no_moves, forced_elimination,
    // recovery_action, victory_elimination, victory_territory, victory_stalemate
    expect(TEACHING_TOPICS.length).toBe(13);
  });
});

describe('parseTeachingTopic', () => {
  it('parses recovery_action as valid topic', () => {
    expect(parseTeachingTopic('recovery_action')).toBe('recovery_action');
  });

  it('returns null for invalid topic', () => {
    expect(parseTeachingTopic('invalid_topic')).toBeNull();
  });

  it('returns null for null input', () => {
    expect(parseTeachingTopic(null)).toBeNull();
  });

  it('returns null for undefined input', () => {
    expect(parseTeachingTopic(undefined)).toBeNull();
  });
});

describe('useTeachingOverlay hook', () => {
  function TestComponent() {
    const teaching = useTeachingOverlay();

    return (
      <div>
        <span data-testid="is-open">{String(teaching.isOpen)}</span>
        <span data-testid="current-topic">{teaching.currentTopic ?? 'none'}</span>
        <button type="button" onClick={() => teaching.showTopic('recovery_action')}>
          Show Recovery
        </button>
        <button type="button" onClick={teaching.hideTopic}>
          Hide
        </button>
      </div>
    );
  }

  it('starts with no topic selected', () => {
    render(<TestComponent />);

    expect(screen.getByTestId('is-open')).toHaveTextContent('false');
    expect(screen.getByTestId('current-topic')).toHaveTextContent('none');
  });

  it('shows recovery action topic when showTopic is called', () => {
    render(<TestComponent />);

    fireEvent.click(screen.getByRole('button', { name: /show recovery/i }));

    expect(screen.getByTestId('is-open')).toHaveTextContent('true');
    expect(screen.getByTestId('current-topic')).toHaveTextContent('recovery_action');
  });

  it('hides topic when hideTopic is called', () => {
    render(<TestComponent />);

    fireEvent.click(screen.getByRole('button', { name: /show recovery/i }));
    expect(screen.getByTestId('is-open')).toHaveTextContent('true');

    fireEvent.click(screen.getByRole('button', { name: /hide/i }));
    expect(screen.getByTestId('is-open')).toHaveTextContent('false');
    expect(screen.getByTestId('current-topic')).toHaveTextContent('none');
  });
});

describe('TeachingOverlay - bottom-right position', () => {
  it('renders in bottom-right position without Dialog wrapper', () => {
    const onClose = jest.fn();

    const { container } = render(
      <TeachingOverlay
        topic="recovery_action"
        isOpen={true}
        onClose={onClose}
        position="bottom-right"
      />
    );

    // Stays in the corner, so the board can still be used
    const fixedContainer = container.querySelector('.fixed.bottom-4');
    expect(fixedContainer).toBeInTheDocument();
  });

  it('closes on Escape key in bottom-right position', () => {
    const onClose = jest.fn();

    render(
      <TeachingOverlay
        topic="recovery_action"
        isOpen={true}
        onClose={onClose}
        position="bottom-right"
      />
    );

    fireEvent.keyDown(window, { key: 'Escape', code: 'Escape' });
    expect(onClose).toHaveBeenCalledTimes(1);
  });
});
