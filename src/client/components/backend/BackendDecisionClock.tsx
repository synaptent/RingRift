import React, { createContext, useContext } from 'react';
import { LineClockReady, useStackPaymentVisibility } from '../../hooks/useLineRewardVisibility';
import { useGameState } from '../../hooks/useGameState';
import {
  useBackendDecisionUI,
  type BackendDecisionUIState,
} from '../../hooks/useBackendDecisionUI';
import { useDecisionCountdown } from '../../hooks/useDecisionCountdown';
import {
  useGameAnnouncements,
  ScreenReaderAnnouncer,
  useGameStateAnnouncements,
  type GameStateAnnouncementOptions,
} from '../ScreenReaderAnnouncer';
import type { ChoiceViewModel } from '../../adapters/choiceViewModels';
import { ChoiceDialog, type ChoiceDialogProps } from '../ChoiceDialog';
import { TurnGuidePanel, type TurnGuidePanelProps } from '../game/TurnGuidePanel';

interface ClockProps {
  choiceViewModel: ChoiceViewModel | undefined;
  timeRemainingMs: number | null;
  /** The server gave less time than this screen had counted on. */
  isServerCapped: boolean;
}

type CurrentDecision = Pick<
  BackendDecisionUIState,
  'pendingChoice' | 'choiceDeadline' | 'respondToChoice'
>;
const Decision = createContext<CurrentDecision | null>(null);

export function useCurrentDecision() {
  const value = useContext(Decision);
  if (!value) throw new Error('Missing BackendDecisionClock');
  return value;
}

const Clock = createContext<ClockProps | null>(null);

function useClock() {
  const value = useContext(Clock);
  if (!value) throw new Error('Missing BackendDecisionClock');
  return value;
}

// The host supplies stable children. Clock updates reach only the components
// that read the time. A change to the game still flows through normal context.
export function BackendDecisionClock({ children }: React.PropsWithChildren) {
  const { decisionPhaseTimeoutWarning } = useGameState();
  const {
    pendingChoice,
    choiceDeadline,
    respondToChoice,
    pendingChoiceView,
    choiceTimeRemainingMs,
  } = useBackendDecisionUI();
  const decision = React.useMemo(
    () => ({ pendingChoice, choiceDeadline, respondToChoice }),
    [pendingChoice, choiceDeadline, respondToChoice]
  );
  const { effectiveTimeRemainingMs, isServerCapped } = useDecisionCountdown({
    pendingChoice,
    choiceDeadline,
    baseTimeRemainingMs: choiceTimeRemainingMs,
    timeoutWarning: decisionPhaseTimeoutWarning,
  });
  const clock: ClockProps = {
    choiceViewModel: pendingChoiceView?.viewModel,
    timeRemainingMs: effectiveTimeRemainingMs ?? choiceTimeRemainingMs ?? null,
    isServerCapped,
  };
  return (
    <Decision.Provider value={decision}>
      <Clock.Provider value={clock}>{children}</Clock.Provider>
    </Decision.Provider>
  );
}

export function DecisionAnnouncements(
  props: Omit<GameStateAnnouncementOptions, 'timeRemaining' | 'announce'>
) {
  const { timeRemainingMs } = useClock();
  const { queue, announce, removeAnnouncement } = useGameAnnouncements();
  useGameStateAnnouncements({
    ...props,
    announce,
    timeRemaining: timeRemainingMs,
  });
  return <ScreenReaderAnnouncer queue={queue} onAnnouncementSpoken={removeAnnouncement} />;
}

/** The turn guide with the time left for a choice, if the player has one to make. */
export function TimedTurnGuide({
  timed,
  timeoutAction,
  children,
  ...props
}: Omit<TurnGuidePanelProps, 'countdownMs' | 'stackPaymentNotice'> & {
  timed: boolean;
  timeoutAction?: string | undefined;
}) {
  const { timeRemainingMs } = useClock();
  const { pendingChoice } = useCurrentDecision();
  const paymentNotice = useStackPaymentVisibility(
    pendingChoice,
    timed && timeRemainingMs !== null && timeRemainingMs > 0
  );
  const payingForStack =
    timed &&
    timeRemainingMs !== null &&
    pendingChoice?.type === 'ring_elimination' &&
    ((pendingChoice.eliminationContext === 'line' && props.guide.topic === 'line_bonus') ||
      (pendingChoice.eliminationContext === 'territory' && props.guide.topic === 'territory'));
  const notice = timed && timeoutAction && (
    <p ref={paymentNotice} className={payingForStack ? 'text-soft leading-tight' : 'text-soft'}>
      {payingForStack ? 'At 0:00' : 'If time runs out,'} the game will {timeoutAction}.
    </p>
  );
  return (
    <TurnGuidePanel
      {...props}
      countdownMs={timed ? timeRemainingMs : null}
      stackPaymentNotice={payingForStack && notice}
    >
      {!payingForStack && notice}
      <LineClockReady.Provider value={timeRemainingMs !== null}>{children}</LineClockReady.Provider>
    </TurnGuidePanel>
  );
}

export function TimedChoiceDialog(
  props: Omit<ChoiceDialogProps, 'choiceViewModel' | 'timeRemainingMs' | 'isServerCapped'>
) {
  const { choiceViewModel, ...time } = useClock();
  return <ChoiceDialog {...props} {...time} choiceViewModel={choiceViewModel} />;
}
