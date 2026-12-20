import React, { createContext, useContext } from 'react';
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
import { BackendGameSidebar, type BackendGameSidebarProps } from './BackendGameSidebar';

type ClockProps = Pick<
  BackendGameSidebarProps,
  'pendingChoiceView' | 'reconciledDecisionTimeRemainingMs' | 'isDecisionServerCapped'
>;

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
    baseTimeRemainingMs: choiceTimeRemainingMs,
    timeoutWarning: decisionPhaseTimeoutWarning,
  });
  const clock: ClockProps = {
    pendingChoiceView,
    reconciledDecisionTimeRemainingMs: effectiveTimeRemainingMs ?? choiceTimeRemainingMs ?? null,
    isDecisionServerCapped: isServerCapped,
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
  const { reconciledDecisionTimeRemainingMs } = useClock();
  const { queue, announce, removeAnnouncement } = useGameAnnouncements();
  useGameStateAnnouncements({
    ...props,
    announce,
    timeRemaining: reconciledDecisionTimeRemainingMs,
  });
  return <ScreenReaderAnnouncer queue={queue} onAnnouncementSpoken={removeAnnouncement} />;
}

export function TimedGameSidebar(props: Omit<BackendGameSidebarProps, keyof ClockProps>) {
  const clock = useClock();
  const { hudViewModel } = props;
  const phase = hudViewModel.decisionPhase;
  const hud = phase?.showCountdown
    ? {
        ...hudViewModel,
        decisionPhase: {
          ...phase,
          timeRemainingMs: clock.reconciledDecisionTimeRemainingMs ?? phase.timeRemainingMs,
          isServerCapped: clock.isDecisionServerCapped,
        },
      }
    : hudViewModel;
  return <BackendGameSidebar {...props} {...clock} hudViewModel={hud} />;
}
