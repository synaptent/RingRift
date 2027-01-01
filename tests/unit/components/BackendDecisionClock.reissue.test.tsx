import { act, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  BackendDecisionClock,
  TimedChoiceDialog,
  TimedTurnGuide,
} from '../../../src/client/components/backend/BackendDecisionClock';
import type { LineRewardChoice, PlayerChoice } from '../../../src/shared/types/game';
import type { DecisionPhaseTimeoutWarningPayload } from '../../../src/shared/types/websocket';

const choice: LineRewardChoice = {
  id: 'line',
  gameId: 'g1',
  playerNumber: 1,
  type: 'line_reward_option',
  prompt: 'Choose line reward',
  timeoutMs: 20_000,
  options: ['option_1_collapse_all_and_eliminate', 'option_2_min_collapse_no_elimination'],
};

function warning(): DecisionPhaseTimeoutWarningPayload {
  return {
    type: 'decision_phase_timeout_warning',
    data: { gameId: 'g1', playerNumber: 1, phase: 'line_processing', remainingMs: 3000 },
    timestamp: new Date().toISOString(),
  };
}

let mockGame: {
  pendingChoice: PlayerChoice;
  choiceDeadline: number;
  decisionPhaseTimeoutWarning: DecisionPhaseTimeoutWarningPayload | null;
};
jest.mock('../../../src/client/contexts/GameContext', () => ({ useGame: () => mockGame }));

function dialog(deadline: number, alert: DecisionPhaseTimeoutWarningPayload | null) {
  const pendingChoice = { ...choice };
  mockGame = { pendingChoice, choiceDeadline: deadline, decisionPhaseTimeoutWarning: alert };
  return (
    <BackendDecisionClock>
      <TimedChoiceDialog choice={pendingChoice} deadline={deadline} onSelectOption={jest.fn()} />
    </BackendDecisionClock>
  );
}

describe('server cap on a reissued decision', () => {
  beforeEach(() => {
    jest.useFakeTimers();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  it('puts the deadline and automatic payment before the longer line explanation', () => {
    mockGame = {
      pendingChoice: {
        ...choice,
        type: 'ring_elimination',
        eliminationContext: 'line',
        timeoutAction: 'remove 1 ring at 1,0',
        options: [
          {
            moveId: 'pay',
            stackPosition: { x: 1, y: 0 },
            capHeight: 2,
            totalHeight: 2,
            ringsToEliminate: 1,
          },
        ],
      },
      choiceDeadline: Date.now() + 20_000,
      decisionPhaseTimeoutWarning: null,
    };
    render(
      <BackendDecisionClock>
        <TimedTurnGuide
          timed
          phase="line_processing"
          guide={{
            title: 'Pay for your line',
            text: 'Only the marked stack can pay.',
            topic: 'line_bonus',
          }}
          lastTurn="Other player moved."
          timeoutAction="remove 1 ring at b8"
        />
      </BackendDecisionClock>
    );
    const clock = screen.getByTestId('decision-countdown');
    const cost = screen.getByText('At 0:00 the game will remove 1 ring at b8.');
    const detail = screen.getByText('Only the marked stack can pay.');
    const recap = screen.getByText('Other player moved.');
    expect(clock).toHaveTextContent('0:20');
    const instruction = screen.getByRole('status');
    expect(instruction).toContainElement(cost);
    expect(instruction).toContainElement(detail);
    expect(instruction).not.toContainElement(clock);
    expect(instruction).toHaveTextContent('Pay for your line');
    expect(cost.compareDocumentPosition(recap) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(clock.compareDocumentPosition(cost) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(cost.compareDocumentPosition(detail) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
  });

  it('puts the server’s two-ring default first even when the first stack costs three', () => {
    mockGame = {
      pendingChoice: {
        ...choice,
        type: 'ring_elimination',
        eliminationContext: 'territory',
        timeoutAction: 'remove 2 rings at 6,7',
        options: [
          {
            moveId: 'tall',
            stackPosition: { x: 1, y: 0 },
            capHeight: 3,
            totalHeight: 4,
            ringsToEliminate: 3,
          },
          {
            moveId: 'short',
            stackPosition: { x: 6, y: 7 },
            capHeight: 2,
            totalHeight: 2,
            ringsToEliminate: 2,
          },
        ],
      },
      choiceDeadline: Date.now() + 20_000,
      decisionPhaseTimeoutWarning: null,
    };
    render(
      <BackendDecisionClock>
        <TimedTurnGuide
          timed
          phase="territory_processing"
          guide={{
            title: 'Pay for your territory',
            text: 'Press a marked stack.',
            topic: 'territory',
          }}
          timeoutAction="remove 2 rings at g1"
        />
      </BackendDecisionClock>
    );
    const notice = screen.getByText(/remove 2 rings at g1/);
    const detail = screen.getByText('Press a marked stack.');
    expect(notice.compareDocumentPosition(detail) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const status = screen.getByRole('status');
    expect(status).toHaveTextContent('Pay for your territory');
    expect(status).toContainElement(notice);
    expect(status).not.toContainElement(screen.getByTestId('decision-countdown'));
  });

  it('retires a spent cap when the same choice ID gets a new deadline', () => {
    const { rerender } = render(dialog(Date.now() + 20_000, warning()));
    expect(screen.getByRole('timer')).toHaveTextContent('Time left3s');
    act(() => {
      jest.advanceTimersByTime(3000);
    });
    expect(screen.getByRole('timer')).toHaveTextContent('Time left0s');

    rerender(dialog(Date.now() + 20_000, null));
    expect(screen.getByRole('timer')).toHaveTextContent('Time left20s');
    expect(screen.getByRole('timer')).not.toHaveAttribute('data-server-capped');
  });

  it('counts a new warning from the reissued deadline even at the same reported duration', () => {
    const { rerender } = render(dialog(Date.now() + 20_000, warning()));
    act(() => {
      jest.advanceTimersByTime(2000);
    });
    const deadline = Date.now() + 12_000;
    rerender(dialog(deadline, warning()));
    expect(screen.getByRole('timer')).toHaveTextContent('Time left3s');
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    rerender(dialog(deadline, null));
    expect(screen.getByRole('timer')).toHaveTextContent('Time left2s');
    expect(screen.getByRole('timer')).toHaveAttribute('data-server-capped', 'true');
  });
});
