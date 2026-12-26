import { act, render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import {
  BackendDecisionClock,
  TimedChoiceDialog,
} from '../../../src/client/components/backend/BackendDecisionClock';
import type { LineRewardChoice } from '../../../src/shared/types/game';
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
  pendingChoice: LineRewardChoice;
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
