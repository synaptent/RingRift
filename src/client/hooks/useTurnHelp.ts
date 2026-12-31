import { useEffect, useMemo, useRef, type MouseEvent } from 'react';
import { preventHeldEnter } from '../utils/playbackShortcuts';
import type { HUDViewModel } from '../adapters/gameViewModels';
import {
  useTeachingOverlay,
  type TeachingRulesContext,
  type TeachingTopic,
  type WeirdStateOverlayContext,
} from '../components/TeachingOverlay';
import type { GamePhase } from '../../shared/types/game';
import type { RulesUxWeirdStateType } from '../../shared/telemetry/rulesUxEvents';
import {
  getWeirdStateReasonForType,
  isSurfaceableWeirdStateType,
} from '../../shared/engine/weirdStateReasons';
import {
  logHelpOpenEvent,
  logRulesUxEvent,
  newHelpSessionId,
  newOverlaySessionId,
  sendRulesUxEvent,
} from '../utils/rulesUxTelemetry';

export interface RulesUxHelpContext extends TeachingRulesContext {
  aiDifficulty?: number | undefined;
  rulesConcept?: string | undefined;
  scenarioId?: string | undefined;
}

/** Practice positions open the matching explanation the first time it applies. */
const SCENARIO_HELP: Record<string, { topic: TeachingTopic; phases: GamePhase[] }> = {
  capture_basic: { topic: 'capturing', phases: ['movement', 'capture'] },
  chain_capture_mandatory: { topic: 'chain_capture', phases: ['chain_capture'] },
  lines_basic: { topic: 'line_bonus', phases: ['line_processing'] },
  lines_overlength_option2: { topic: 'line_bonus', phases: ['line_processing'] },
  territory_basic: { topic: 'territory', phases: ['territory_processing'] },
  territory_near_victory: { topic: 'territory', phases: ['territory_processing'] },
  territory_mini_region_q23: { topic: 'territory', phases: ['territory_processing'] },
  movement_basic: { topic: 'stack_movement', phases: ['movement'] },
  stack_height_mobility: { topic: 'stack_movement', phases: ['movement'] },
};

const RARE_SITUATION_TOPIC: Partial<Record<string, TeachingTopic>> = {
  'active-no-moves-movement': 'active_no_moves',
  'forced-elimination': 'forced_elimination',
  'structural-stalemate': 'victory_stalemate',
};

/**
 * Opens the longer explanations from the game page and counts how often players
 * need them, which shows where the rules are hard to follow.
 */
export function useTurnHelp(
  viewModel: HUDViewModel | null,
  context: RulesUxHelpContext,
  isSandbox: boolean,
  lessonOwner?: object | string | null
) {
  const { boardType, numPlayers: seats, aiDifficulty, rulesConcept, scenarioId } = context;
  // A local player can move while the card is open. Track the recorded
  // step so clock ticks and selections leave the current explanation visible.
  const localMove =
    isSandbox && viewModel?.players.some((player) => player.isCurrentPlayer && !player.aiInfo.isAI)
      ? viewModel.moveNumber
      : undefined;
  const owner = useMemo(
    () => (localMove === undefined ? lessonOwner : { lessonOwner, localMove }),
    [lessonOwner, localMove]
  );
  const { currentTopic, isOpen, showTopic, hideTopic, focusRequest, openingGuard } =
    useTeachingOverlay(viewModel ? owner : null);
  const phase = viewModel?.phase.phaseKey;
  const numPlayers = seats ?? viewModel?.players.length ?? 2;
  const weirdState = viewModel?.weirdState;
  const situation =
    weirdState && isSurfaceableWeirdStateType(weirdState.type as RulesUxWeirdStateType)
      ? weirdState
      : undefined;
  const situationType = situation?.type as RulesUxWeirdStateType | undefined;

  const about = useMemo(
    () => ({
      ...(rulesConcept ? { rulesConcept } : {}),
      ...(scenarioId ? { scenarioId } : {}),
      ...(aiDifficulty !== undefined ? { aiDifficulty } : {}),
    }),
    [aiDifficulty, rulesConcept, scenarioId]
  );

  const openCounts = useRef<Record<string, number>>({});
  const helpSessionId = useRef<string | null>(null);
  const shownForScenario = useRef(new Set<string>());
  const situationSession = useRef<string | null>(null);
  const overlayContext = useRef<WeirdStateOverlayContext | null>(null);

  useEffect(() => {
    if (!isOpen || !currentTopic || !boardType) return;
    const count = (openCounts.current[currentTopic] ?? 0) + 1;
    openCounts.current[currentTopic] = count;
    helpSessionId.current ??= newHelpSessionId();
    const event = { boardType, numPlayers, topic: currentTopic, ...about };
    void logHelpOpenEvent({
      ...event,
      source: 'hud',
      entrypoint: 'hud_help_chip',
      helpSessionId: helpSessionId.current,
    });
    void sendRulesUxEvent({ type: 'rules_help_open', ...event });
    if (count >= 2) {
      void sendRulesUxEvent({ type: 'rules_help_repeat', ...event, repeatCount: count });
    }
    // Count each opening once, not each later change to the game.
  }, [isOpen, currentTopic]);

  useEffect(() => {
    const help = rulesConcept ? SCENARIO_HELP[rulesConcept] : undefined;
    if (!help || !scenarioId || !phase || !help.phases.includes(phase)) return;
    const key = `${scenarioId}:${help.topic}`;
    if (shownForScenario.current.has(key)) return;
    shownForScenario.current.add(key);
    showTopic(help.topic);
  }, [phase, rulesConcept, scenarioId]);

  useEffect(() => {
    if (!situationType || !boardType) {
      situationSession.current = null;
      return;
    }
    situationSession.current = newOverlaySessionId();
    void logRulesUxEvent({
      type: 'weird_state_banner_impression',
      boardType,
      numPlayers,
      source: 'hud',
      ...getWeirdStateReasonForType(situationType),
      overlaySessionId: situationSession.current,
      ...about,
    });
    // One impression per situation.
  }, [situationType, boardType]);

  useEffect(() => {
    if (!isOpen) overlayContext.current = null;
  }, [isOpen]);

  const showSituation = (event: MouseEvent<HTMLButtonElement>) => {
    const topic = situationType && RARE_SITUATION_TOPIC[situationType];
    if (!topic) return;
    if (boardType) {
      const reason = getWeirdStateReasonForType(situationType);
      situationSession.current ??= newOverlaySessionId();
      const overlaySessionId = situationSession.current;
      void logRulesUxEvent({
        type: 'weird_state_details_open',
        boardType,
        numPlayers,
        source: 'hud',
        ...reason,
        overlaySessionId,
        topic,
        ...about,
      });
      void sendRulesUxEvent({
        type: 'rules_weird_state_help',
        boardType,
        numPlayers,
        weirdStateType: situationType,
        topic,
        ...about,
      });
      overlayContext.current = {
        ...reason,
        boardType,
        numPlayers,
        ...(isSandbox ? { isSandbox: true } : {}),
        overlaySessionId,
      };
    }
    showTopic(topic, event);
  };

  return {
    /** A rare rules situation that needs a sentence of its own, if there is one. */
    situation,
    showTopic,
    situationButton:
      situation && RARE_SITUATION_TOPIC[situation.type]
        ? { onClick: showSituation, onKeyDown: preventHeldEnter }
        : undefined,
    overlay:
      isOpen && currentTopic
        ? {
            topic: currentTopic,
            isOpen: true,
            onClose: hideTopic,
            focusRequest,
            openingGuard,
            weirdStateOverlayContext: overlayContext.current,
            boardType,
            numPlayers,
            rulesOptions: context.rulesOptions,
          }
        : null,
  };
}
