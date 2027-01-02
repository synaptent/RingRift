import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { BOARD_CONFIGS } from '../../shared/types/game';
import { computeTerritoryVictoryMinimum } from '../../shared/engine/core';
import { rulesForNewGame } from '../../shared/engine/standardRules';
import type { LocalConfig } from '../contexts/SandboxContext';
import { ringsOutWin } from './game/WaysToWin';
import {
  ONBOARDING_COPY,
  logHelpOpenEvent,
  newHelpSessionId,
  sendRulesUxEvent,
} from '../utils/rulesUxTelemetry';
import { usePressGuard } from '../hooks/useRematchPress';
import { Dialog } from './ui/Dialog';
import {
  WelcomeIllustration,
  PlacementIllustration,
  MovementIllustration,
  CaptureIllustration,
  EliminationIcon,
  TerritoryIcon,
  LastStandingIcon,
  ReadyToPlayIllustration,
} from './onboarding/OnboardingIllustrations';

interface OnboardingModalProps {
  isOpen: boolean;
  setup?: Pick<LocalConfig, 'boardType' | 'numPlayers' | 'rules'>;
  onClose: () => void;
  onStartTutorial: (event?: React.MouseEvent<HTMLButtonElement>) => void;
}

interface StepProps {
  onVictoryConceptClick?: (conceptId: string) => void;
  setup: OnboardingModalProps['setup'];
}

const ONBOARDING_TOPIC = 'onboarding';

/**
 * Step indicator for the onboarding flow
 */
function StepIndicator({ currentStep, totalSteps }: { currentStep: number; totalSteps: number }) {
  return (
    <div className="flex justify-center gap-2">
      {Array.from({ length: totalSteps }, (_, i) => (
        <div
          key={i}
          className={`w-2 h-2 rounded-full transition-colors duration-300 ${
            i === currentStep ? 'bg-emerald-500' : 'bg-slate-600'
          }`}
        />
      ))}
    </div>
  );
}

/**
 * Welcome step content
 */
function WelcomeStep(_: StepProps) {
  const { title, body } = ONBOARDING_COPY.intro;
  return (
    <div className="text-center space-y-4">
      <WelcomeIllustration />
      <h2 className="text-2xl font-bold text-slate-100">{title}</h2>
      <p className="text-slate-300 max-w-md mx-auto">{body}</p>
    </div>
  );
}

/**
 * Game phases overview step
 */
function PhasesStep(_: StepProps) {
  const phases = ONBOARDING_COPY.phases;

  const getPhaseIllustration = (id: string) => {
    switch (id) {
      case 'sandbox.phase.ring_placement':
        return <PlacementIllustration />;
      case 'sandbox.phase.movement':
        return <MovementIllustration />;
      case 'sandbox.phase.capture':
        return <CaptureIllustration />;
      default:
        return null;
    }
  };

  return (
    <div className="space-y-4">
      <div className="space-y-1 text-center">
        <h2 className="text-xl font-bold text-slate-100">How a turn goes</h2>
      </div>
      <div className="space-y-3">
        {phases.map((phase) => (
          <div key={phase.id} className="flex items-center gap-3 bg-slate-800/50 rounded-lg p-3">
            {getPhaseIllustration(phase.id)}
            <div>
              <div className="font-semibold text-slate-100">{phase.title}</div>
              <div className="text-sm text-slate-400">
                {PHASE_SHORT_DESCRIPTIONS[phase.id] ?? phase.body}
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

/**
 * Victory conditions step
 */
const PHASE_SHORT_DESCRIPTIONS: Record<string, string> = {
  'sandbox.phase.ring_placement':
    'Put one to three rings on an empty space, or add one to any stack.',
  'sandbox.phase.movement':
    'Slide that stack in a straight line, at least as far as it is tall. It leaves a marker behind.',
  'sandbox.phase.capture':
    'Jump a stack to take its top ring. Keep jumping while another capture is possible.',
};

const VICTORY_SHORT_DESCRIPTIONS: Record<string, string> = {
  'onboarding.victory.elimination':
    'Knock rings out of the game. A turn scores those rings times your stacks at the end of the turn. Reach the target to win.',
  'onboarding.victory.territory':
    'Turn lines of markers into territory and claim areas you seal off. With two players, own at least half the board, and more than your rival, to win.',
  'onboarding.victory.lps':
    'Be the only player who can place, move or capture for three rounds in a row.',
};

function VictoryStep({ onVictoryConceptClick, setup }: StepProps) {
  const boardType = setup?.boardType ?? 'square8';
  const numPlayers = setup?.numPlayers ?? 2;
  const rules = rulesForNewGame(boardType, numPlayers, setup?.rules);
  const concepts = ONBOARDING_COPY.victoryConcepts.map((concept) => {
    if (!rules.scoring && concept.id === 'onboarding.victory.elimination') {
      const { name, text } = ringsOutWin();
      return { ...concept, title: name, body: text };
    }
    if (numPlayers > 2 && concept.id === 'onboarding.victory.territory') {
      if (!rules.landTarget) return concept;
      const spaces = BOARD_CONFIGS[boardType].totalSpaces;
      const goal = computeTerritoryVictoryMinimum(spaces, numPlayers, rules);
      return { ...concept, body: `${goal} spaces win, whatever the others hold.` };
    }
    if (!Object.prototype.hasOwnProperty.call(VICTORY_SHORT_DESCRIPTIONS, concept.id)) {
      return concept;
    }
    return { ...concept, body: VICTORY_SHORT_DESCRIPTIONS[concept.id] };
  });

  const getConceptIcon = (id: string) => {
    switch (id) {
      case 'onboarding.victory.elimination':
        return <EliminationIcon />;
      case 'onboarding.victory.territory':
        return <TerritoryIcon />;
      case 'onboarding.victory.lps':
        return <LastStandingIcon />;
      default:
        return null;
    }
  };

  return (
    <div className="space-y-4">
      <h2 className="text-xl font-bold text-slate-100 text-center">Three ways to win</h2>
      <div className="space-y-3">
        {concepts.map((concept) => (
          <button
            key={concept.id}
            type="button"
            onClick={() => onVictoryConceptClick?.(concept.id)}
            className="w-full flex items-center gap-3 bg-slate-800/50 rounded-lg p-3 text-left hover:bg-slate-800/80 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:ring-offset-2 focus:ring-offset-slate-900"
          >
            {getConceptIcon(concept.id)}
            <div>
              <div className="font-semibold text-slate-100">{concept.title}</div>
              <div className="text-sm text-slate-400">{concept.body}</div>
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}

/**
 * Ready to play step
 */
function ReadyStep(_: StepProps) {
  return (
    <div className="text-center space-y-4">
      <ReadyToPlayIllustration />
      <h2 className="text-2xl font-bold text-slate-100">Ready to play</h2>
      <p className="text-slate-300 max-w-md mx-auto">
        In the guided game you play an easy computer, and each step is explained as you reach it.
      </p>
      <div className="bg-emerald-900/30 border border-emerald-700/50 rounded-lg p-4 mt-4">
        <p className="text-sm text-emerald-200">
          <strong>Tip:</strong> Press{' '}
          <kbd className="px-1.5 py-0.5 bg-slate-700 rounded text-xs">?</kbd> anytime during the
          game to see keyboard shortcuts and controls.
        </p>
      </div>
    </div>
  );
}

const STEPS: Array<(props: StepProps) => React.ReactElement> = [
  WelcomeStep,
  PhasesStep,
  VictoryStep,
  ReadyStep,
];

/**
 * Onboarding Modal for first-time players
 *
 * Displays a multi-step introduction to RingRift's core concepts.
 */
export function OnboardingModal({ isOpen, setup, onClose, onStartTutorial }: OnboardingModalProps) {
  const boardType = setup?.boardType ?? 'square8';
  const numPlayers = setup?.numPlayers ?? 2;
  const rulesConcept = `board_intro_${boardType}`;
  const [currentStep, setCurrentStep] = useState(0);
  const primaryButtonRef = useRef<HTMLButtonElement | null>(null);
  const backRef = useRef<HTMLButtonElement>(null);
  const lessonRef = useRef<HTMLDivElement>(null);

  const isLastStep = currentStep === STEPS.length - 1;
  const isFirstStep = currentStep === 0;
  // Let Next turn pages quickly. On the last page a repeat can hit Start or the backdrop.
  const { guard: openingGuard, guardDismiss: guardNext } = usePressGuard(isLastStep);

  const helpSessionIdRef = useRef<string | null>(null);
  const openedAtRef = useRef<number | null>(null);
  const prevIsOpenRef = useRef(false);

  // Emit rules-UX telemetry when the onboarding modal is opened/closed.
  useEffect(() => {
    const prev = prevIsOpenRef.current;
    prevIsOpenRef.current = isOpen;

    if (isOpen && !prev) {
      openedAtRef.current = Date.now();
      if (!helpSessionIdRef.current) {
        helpSessionIdRef.current = newHelpSessionId();
      }
      const helpSessionId = helpSessionIdRef.current;

      const baseEvent = {
        boardType,
        numPlayers,
        topic: ONBOARDING_TOPIC,
        rulesConcept,
        isSandbox: true,
      } as const;

      void logHelpOpenEvent({
        boardType,
        numPlayers,
        difficulty: 'tutorial',
        rulesConcept,
        topic: ONBOARDING_TOPIC,
        source: 'sandbox',
        entrypoint: 'sandbox_toolbar_help',
        isRanked: false,
        isCalibrationGame: false,
        isSandbox: true,
        helpSessionId,
      });

      void sendRulesUxEvent({
        type: 'rules_help_open',
        ...baseEvent,
      });
    } else if (!isOpen && prev && openedAtRef.current != null) {
      const openedAt = openedAtRef.current;
      openedAtRef.current = null;
      const msSinceOpen = Math.max(0, Date.now() - openedAt);
      const helpSessionId = helpSessionIdRef.current ?? newHelpSessionId();
      helpSessionIdRef.current = helpSessionId;

      void sendRulesUxEvent({
        type: 'help_topic_view',
        boardType,
        numPlayers,
        topic: ONBOARDING_TOPIC,
        rulesConcept,
        isSandbox: true,
        helpSessionId,
        payload: {
          topic_id: 'onboarding.summary',
          ms_since_help_open: msSinceOpen,
        },
      });
    }
  }, [isOpen, boardType, numPlayers, rulesConcept]);

  // Reset step when modal opens
  useEffect(() => {
    if (isOpen) {
      setCurrentStep(0);
    }
  }, [isOpen]);

  // Keep the scroll region mounted for keyboard readers. Only the content changes.
  useLayoutEffect(() => {
    if (lessonRef.current) lessonRef.current.scrollTop = 0;
  }, [currentStep]);

  const changeStep = useCallback((step: number) => {
    // Move focus before a concept button disappears or Back becomes disabled.
    const lesson = lessonRef.current;
    if (lesson?.contains(document.activeElement)) {
      lesson.focus({ preventScroll: true });
    } else if (step === 0 && document.activeElement === backRef.current) {
      primaryButtonRef.current?.focus();
    }
    setCurrentStep(step);
  }, []);

  // Keyboard navigation
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      if (!isOpen || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;

      if (e.key === 'Enter') {
        // Back can transfer focus to Next, which in turn becomes Start.
        // Stop both native button activation and the lesson shortcut on repeats.
        if (e.repeat) {
          e.preventDefault();
          return;
        }
        // Do not hijack Enter when focus is on an interactive control (button/link/input);
        // otherwise pressing Enter on Skip/Back/Next double-fires or overrides the button.
        const target = e.target;
        if (
          target instanceof HTMLElement &&
          target.closest('button, a, input, select, textarea, [role="button"]')
        ) {
          return;
        }
      }

      if (e.key === 'ArrowRight' || e.key === 'Enter') {
        if (isLastStep) {
          // Holding the arrow turns the pages. Starting the game needs a new press.
          if (!e.repeat) onStartTutorial();
        } else {
          changeStep(currentStep + 1);
        }
      } else if (e.key === 'ArrowLeft' && !isFirstStep) {
        changeStep(currentStep - 1);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, isLastStep, isFirstStep, currentStep, changeStep, onStartTutorial]);

  const handleVictoryConceptClick = (conceptId: string) => {
    const helpSessionId = helpSessionIdRef.current ?? newHelpSessionId();
    helpSessionIdRef.current = helpSessionId;

    const openedAt = openedAtRef.current;
    const msSinceHelpOpen =
      typeof openedAt === 'number' ? Math.max(0, Date.now() - openedAt) : undefined;

    const payload: Record<string, unknown> = {
      topic_id: conceptId,
    };
    if (msSinceHelpOpen !== undefined) {
      payload.ms_since_help_open = msSinceHelpOpen;
    }

    void sendRulesUxEvent({
      type: 'help_topic_view',
      boardType,
      numPlayers,
      topic: ONBOARDING_TOPIC,
      rulesConcept,
      isSandbox: true,
      helpSessionId,
      payload,
    });
  };

  if (!isOpen) return null;

  const CurrentStepComponent = STEPS[currentStep];

  return (
    <Dialog
      isOpen={isOpen}
      onClose={onClose}
      openingGuard={openingGuard}
      labelledBy="onboarding-title"
      initialFocusRef={primaryButtonRef}
      backdropClassName="bg-black/70 backdrop-blur-sm"
      className="@container mx-[min(4vw,1rem)] flex max-h-[94dvh] w-full min-w-0 max-w-xl flex-col gap-[min(2dvh,1rem)] overflow-y-auto overscroll-contain rounded-xl border border-slate-700 bg-slate-900 p-[min(4vw,3dvh,1.5rem)] shadow-2xl wrap-anywhere"
    >
      <h2 id="onboarding-title" className="sr-only">
        RingRift onboarding
      </h2>

      <div className="flex shrink-0 items-center justify-between">
        <StepIndicator currentStep={currentStep} totalSteps={STEPS.length} />
        <button
          onClick={onClose}
          className="min-h-[44px] min-w-[44px] text-slate-400 hover:text-slate-200 text-sm transition-colors"
          aria-label="Skip introduction"
        >
          Skip
        </button>
      </div>

      {/* Only the lesson scrolls. A new step starts at the top, including on Back. */}
      <div
        ref={lessonRef}
        role="region"
        aria-labelledby="onboarding-title"
        tabIndex={0}
        className="min-h-0 overflow-y-auto overscroll-contain p-[4px] @max-[18rem]:[&_h2]:text-lg @max-[18rem]:[&_h2]:leading-tight @max-[15rem]:[&_svg]:hidden [@media(max-height:420px)]:[&>div>svg]:hidden"
      >
        <CurrentStepComponent onVictoryConceptClick={handleVictoryConceptClick} setup={setup} />
        <p className="text-center text-xs text-slate-500 mt-4">
          Use arrow keys to navigate, Enter to continue
        </p>
      </div>

      {/* Navigation buttons */}
      <div className="flex shrink-0 justify-between items-center gap-2 @max-[12rem]:flex-col @max-[12rem]:items-stretch [&>button]:min-h-[44px] [&>button]:px-[min(3vw,1rem)] [&>button]:py-[min(2dvh,0.5rem)] [&>button]:leading-tight">
        <button
          ref={backRef}
          onClick={() => changeStep(currentStep - 1)}
          disabled={isFirstStep}
          className={`shrink-0 rounded-lg font-medium transition-colors duration-200 ${
            isFirstStep
              ? 'text-slate-600 cursor-not-allowed'
              : 'text-slate-300 hover:text-slate-100 hover:bg-slate-800'
          }`}
        >
          Back
        </button>

        <button
          ref={primaryButtonRef}
          onClick={isLastStep ? onStartTutorial : guardNext(() => changeStep(currentStep + 1))}
          className="bg-emerald-600 text-white rounded-lg hover:bg-emerald-700 font-semibold transition-colors duration-200 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:ring-offset-2 focus:ring-offset-slate-900"
        >
          {isLastStep ? 'Start the guided game' : 'Next'}
        </button>
      </div>
    </Dialog>
  );
}
