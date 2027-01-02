import { useState, useEffect, useMemo, useRef, useCallback, useId, type MouseEvent } from 'react';
import type { BoardType, Move, RulesOptions } from '../../shared/types/game';
import { mayLeaveRings } from '../../shared/engine/leaveRing';
import { normalizeLegacyMoveType } from '../../shared/engine/legacy/legacyMoveTypes';
import { getEffectiveLineLengthThreshold } from '../../shared/engine/rulesConfig';
import type { RulesUxContext, RulesUxWeirdStateType } from '../../shared/telemetry/rulesUxEvents';
import type { RulesWeirdStateReasonCode } from '../../shared/engine/weirdStateReasons';
import {
  TEACHING_SCENARIOS,
  type RulesConcept,
  type TeachingScenarioMetadata,
} from '../../shared/teaching/teachingScenarios';
import { getRulesUxContextForTeachingScenario } from '../../shared/teaching/scenarioTelemetry';
import {
  describeStackMovement,
  logRulesUxEvent,
  newTeachingFlowId,
  TEACHING_TOPICS_COPY,
} from '../utils/rulesUxTelemetry';
import { usePressGuard } from '../hooks/useRematchPress';
import { isPlainKey, isSidebarPlaybackBlocked, preventHeldEnter } from '../utils/playbackShortcuts';
import { Dialog } from './ui/Dialog';

export type TeachingTopic =
  | 'ring_placement'
  | 'stack_movement'
  | 'capturing'
  | 'chain_capture'
  | 'line_bonus'
  | 'line_territory_order'
  | 'territory'
  | 'active_no_moves'
  | 'forced_elimination'
  | 'recovery_action'
  | 'victory_elimination'
  | 'victory_territory'
  | 'victory_stalemate';

export interface TeachingContent {
  title: string;
  description: string;
  tips: string[];
  /** Other names for this rule, so a search on the Help page finds it. */
  alsoKnownAs?: string;
}

/** Use the current game's rules for movement choices and board-specific numbers. */
export interface TeachingRulesContext {
  boardType?: BoardType | undefined;
  numPlayers?: number | undefined;
  rulesOptions?: RulesOptions | undefined;
}

const isKnownBoardType = (value: string) =>
  ['square8', 'hex8', 'square10', 'square19', 'hexagonal'].includes(value);

function knownLineLength(ctx?: TeachingRulesContext | null): number | null {
  if (
    !ctx?.boardType ||
    !isKnownBoardType(ctx.boardType) ||
    typeof ctx.numPlayers !== 'number' ||
    !Number.isInteger(ctx.numPlayers) ||
    ctx.numPlayers < 2
  ) {
    return null;
  }
  return getEffectiveLineLengthThreshold(ctx.boardType, ctx.numPlayers);
}

/** How long a line has to be (RR-CANON-R120), for this game when it is known. */
export function describeLineLengthRequirement(ctx?: TeachingRulesContext | null): string {
  const n = knownLineLength(ctx);
  return n !== null
    ? `In this game a line is ${n} or more of your markers in a row.`
    : 'On the small boards a line is 4 or more of your markers with two players, and 3 or more with three or four. On the other boards it is always 4 or more.';
}

/** The choice a longer line gives (RR-CANON-R122), for this game when it is known. */
export function describeOverlengthLineOptions(ctx?: TeachingRulesContext | null): string {
  const n = knownLineLength(ctx);
  return n !== null
    ? `A line longer than ${n} gives you a choice: take all of it and give up a ring, or take any ${n} in a row for free.`
    : 'A line longer than it needs to be gives you a choice: take all of it and give up a ring, or take just the length it needs, in a row, for free.';
}

const card = (topic: string) => {
  const { heading, body } = TEACHING_TOPICS_COPY[topic];
  return { title: heading, description: body };
};

const choosingRings =
  'To choose, press your stack again before you press where it goes. A ring you have just left cannot be jumped again in the same turn.';

/** @param canLeave When a stack may leave a ring: at moves and jumps, only at jumps, or never. */
function movementLessons(canLeave?: 'either' | 'jumps') {
  const marker =
    'A ring left behind stays put. On a marker, the ring on top at landing comes off. It counts for you even if it belongs to a rival.';
  const scoring =
    'In a points game, each ring out earns one point per stack you own at the end of your turn.';
  const moveLanding = canLeave
    ? [marker, 'If a rival’s ring is now on top, they get the stack.', scoring, choosingRings]
    : [
        'Landing on any marker costs the stack its top ring. If that uncovers a rival’s ring, they get the stack.',
        'You get credit for the ring you lose. In a points game, no stacks at turn end means zero points.',
      ];
  const jumpLanding = canLeave
    ? [
        'On each jump, a stack of two or more rings can leave its top or bottom ring instead of a marker.',
        marker,
        'If a rival’s ring is now on top, they get the stack and your jumps end.',
        scoring,
      ]
    : [
        'Landing on a marker costs your top ring. If a rival’s ring is now on top, they get the stack and your jumps end.',
        'The ring you lose counts as one out. In a points game, that earns one point for each stack you own at the end of your turn.',
      ];
  return {
    stack_movement: {
      ...card('stack_movement'),
      description: describeStackMovement(canLeave),
      tips: [
        'Stacks block a normal move. A jump lands beyond one stack and takes its top ring.',
        ...moveLanding,
        'Territory blocks both moves. You can pass over markers.',
        'Passing over a rival’s marker turns it into yours. Passing over your own marker turns its space into your territory.',
      ],
    },
    capturing: {
      ...card('capturing'),
      alsoKnownAs: 'capture capturing overtaking cap height',
      tips: [
        ...jumpLanding,
        'Count the rings of one colour at the top of each stack. You need at least as many as the stack you jump.',
        'The stack can be next to you or further away, and it can be one of your own. Other stacks and territory block the way, but markers do not.',
        'Land on any open space beyond it, as long as you travel at least as many spaces as your stack has rings.',
      ],
    },
    chain_capture: {
      ...card('chain_capture'),
      alsoKnownAs: 'chain capture',
      tips: [
        'Keep using the stack that just landed. If it can jump more than one stack, you choose which.',
        'You can change direction, and even jump back the way you came.',
        ...jumpLanding,
      ],
    },
  };
}

const lessons = {
  either: movementLessons('either'),
  jumps: movementLessons('jumps'),
  marker: movementLessons(),
};

const leavingRings =
  'In the standard game for two on the small boards, a stack of two or more rings may leave its top or bottom ring behind instead of a marker. On the small hex board it can only do so when it jumps. That ring is a stack of its own, for the player of its colour.';

const TEACHING_CONTENT: Record<TeachingTopic, TeachingContent> = {
  ring_placement: {
    ...card('ring_placement'),
    tips: [
      'The top ring decides who owns a stack, so adding a ring to a rival’s stack makes it yours.',
      'You can only place a ring where the stack will then be able to move or jump.',
      'If one of your stacks can already move, you may skip placing. If none can and you have rings left, you have to place, unless you can come back with a marker.',
    ],
  },
  ...lessons.marker,
  // Without a game at hand, the lessons also name the other rule.
  stack_movement: {
    ...lessons.marker.stack_movement,
    tips: [...lessons.marker.stack_movement.tips, leavingRings, choosingRings],
  },
  capturing: {
    ...lessons.marker.capturing,
    tips: [...lessons.marker.capturing.tips, leavingRings],
  },
  line_bonus: {
    ...card('line_bonus'),
    alsoKnownAs: 'lines and rewards',
    tips: [
      describeLineLengthRequirement(),
      'On a square board a line runs up, across or diagonally. On a hex board it runs in any of the three straight directions.',
      describeOverlengthLineOptions(),
      'The ring you give up counts as one you took out. If you have no stacks, the line is free.',
    ],
  },
  line_territory_order: {
    title: 'What happens first',
    description:
      'After you move and jump, you take your lines. Then you claim the areas you have sealed off.',
    alsoKnownAs: 'line and territory order phase order',
    tips: [
      'If you made more than one line, you choose which to take first. Taking one can break up another.',
      'A line you take becomes territory, so it can seal off an area in the same turn.',
      'If you sealed off more than one area, you choose which to claim first. You pay for each one separately.',
    ],
  },
  territory: {
    ...card('territory'),
    alsoKnownAs: 'region disconnected',
    tips: [
      'An area is sealed off when the edge of the board, territory and markers of one colour close it in, and at least one player with rings on the board has no stack inside.',
      'With three or four players, on every board except the large hexagon, only one player may have stacks inside. In a classic game it can be more.',
      'When you claim it, all its spaces become yours and every ring inside leaves the game. Those rings count as rings you took out.',
      'Normally you pay with one of your stacks outside the area. You lose all the rings of your colour on top of it. In a Simple game, and on the larger boards, you need a second stack outside that stays.',
      'In Skilled and Expert games your last stack may pay too, but you may claim only if you had a stack when your turn began. In an Expert game that limit is off while one player is far ahead: past half the points that win, with more than twice the points of anyone else.',
      'After a recovery slide, each area costs you one of your buried rings outside that area instead.',
      'The markers can be any one player’s. Those that touch the area side-on become your territory too. You may also leave an area unclaimed.',
    ],
  },
  active_no_moves: {
    ...card('active_no_moves'),
    alsoKnownAs: 'no legal moves',
    tips: [
      'If you still have stacks, you have to give up the rings of your colour on top of one of them, unless you claim an area this turn. You choose the stack.',
      'If you have no stacks, you may still be able to slide one of your markers.',
      'If only one player can place, move or jump for three full rounds in a row, that player wins at the start of their next turn. What counts is who really does it. In a classic game, and on joined corners, it is who could.',
    ],
  },
  forced_elimination: {
    ...card('forced_elimination'),
    alsoKnownAs: 'forced elimination',
    tips: [
      'The rings you give up here score no points. In a classic game they count towards your rings out.',
      'Giving up rings does not count as playing when the game checks who is the last one moving.',
    ],
  },
  recovery_action: {
    title: 'Coming back with a marker',
    description:
      'If one of your rings is buried inside a stack, you may be able to slide a marker one space to get it out.',
    alsoKnownAs: 'recovery action buried rings stack-strike temporarily eliminated',
    tips: [
      'If you slide and can make a line, choose a slide that makes one. The line becomes your territory.',
      'If no slide makes a line, you can slide to a neighboring empty space or onto a neighboring stack. Sliding onto a stack uses up the marker and knocks out the top ring of that stack.',
      'It costs you one buried ring. If your line is longer than it needs to be, you can take just the length it needs for free, but that part must include the marker you just moved.',
      'In a Simple game you can do this only when you control no stack and cannot place a ring. In Skilled and Expert games you can also do it beside your stacks, once you have no rings left to place. In an Expert game you can do it without a stack instead of placing a ring.',
      'On the larger boards and in classic games you need to control no stack. You can then do it even with rings left to place, if you skip placing, and you can also skip the slide. If no marker can slide, skipping placement leaves you without a move.',
    ],
  },
  victory_elimination: {
    ...card('victory_elimination'),
    alsoKnownAs: 'ring elimination victory rings out multiplier',
    tips: [
      'Each player’s panel shows the target. With two players on the small square board it is 36 in a Simple game, 60 in a Skilled one and 72 in an Expert one.',
      'Take 3 rings out and end the turn with 4 stacks, and you score 12. End it without a stack and you score nothing.',
      'Rings go out when you land on a marker, take a line, claim an area or come back with a marker. Your own rings count too.',
      'In a classic game there are no points. The number of rings you took out wins.',
      'A ring you take by jumping stays in the game inside your stack, so it does not count.',
    ],
  },
  victory_territory: {
    ...card('victory_territory'),
    alsoKnownAs: 'territory control victory',
    tips: [
      'Each player’s panel shows the target. With two players it is half the board, and your rival must have less: 32 spaces on the small square board and 31 on the small hex board.',
      'With three or four players the target is lower, and it is enough whatever the others hold. In a classic game you also need more than everyone else put together.',
      'Nobody can take territory back from you.',
    ],
  },
  victory_stalemate: {
    ...card('victory_stalemate'),
    alsoKnownAs: 'last player standing stalemate',
    tips: [
      'You have to do it, not only be able to. Placing one ring and losing it on a marker does not count, unless you also take a line or claim an area.',
      'Classic games and games on joined corners go by whether you could place, move or jump, not by whether you did.',
      'Giving up rings because you are stuck does not count, and neither does sliding a marker with no stacks left.',
      'If nobody can do anything at all, the game ends. It also ends after a full round in which nobody really placed, moved or jumped, except with the rules that go by what you could do. The most territory wins, then the most rings out, not points, then the most markers, then the tied player who last completed a turn action. Rings nobody has placed yet count as rings out for their owner.',
    ],
  },
};

/**
 * Mapping from help topics to the primary rulesConcept families
 * they relate to. Used to surface related scenario-driven teaching flows
 * defined in shared teaching metadata.
 */
const TOPIC_RULES_CONCEPTS: Partial<Record<TeachingTopic, RulesConcept[]>> = {
  active_no_moves: ['anm_forced_elimination'],
  forced_elimination: ['anm_forced_elimination'],
  territory: ['territory_mini_region'],
  chain_capture: ['capture_chain_mandatory'],
  line_bonus: ['line_vs_territory_multi_phase'],
  line_territory_order: ['line_vs_territory_multi_phase'],
  victory_stalemate: ['structural_stalemate', 'last_player_standing'],
};

export interface WeirdStateOverlayContext {
  reasonCode: RulesWeirdStateReasonCode;
  rulesContext: RulesUxContext;
  weirdStateType?: RulesUxWeirdStateType;
  boardType: BoardType;
  numPlayers: number;
  isRanked?: boolean;
  isSandbox?: boolean;
  overlaySessionId: string;
}

export interface TeachingOverlayProps extends TeachingRulesContext {
  /** An explicit keyboard activation, distinct from automatic and pointer help. */
  focusRequest?: { opener: HTMLButtonElement } | undefined;
  openingGuard?: ReturnType<typeof usePressGuard>['guard'];
  /** The topic to display */
  topic: TeachingTopic;
  /** Whether the overlay is visible */
  isOpen: boolean;
  /** Callback when overlay is closed */
  onClose: (event?: MouseEvent) => void;
  /** Position hint for the overlay */
  position?: 'center' | 'bottom-right';
  /** Additional CSS classes */
  className?: string;
  /** Optional weird-state context when opened from a weird-state help surface. */
  weirdStateOverlayContext?: WeirdStateOverlayContext | null;
}

/**
 * Teaching content for a topic, with board-specific numbers filled in when
 * the board type and player count are known.
 */
export function getTeachingContent(
  topic: TeachingTopic,
  ctx?: TeachingRulesContext | null
): TeachingContent {
  if (
    ctx?.rulesOptions &&
    (topic === 'stack_movement' || topic === 'capturing' || topic === 'chain_capture')
  ) {
    const canLeave = mayLeaveRings(ctx) ? ctx.rulesOptions.leaveRing || 'marker' : 'marker';
    return lessons[canLeave][topic];
  }
  const base = TEACHING_CONTENT[topic];
  if (knownLineLength(ctx) === null) return base;
  const genericLine = describeLineLengthRequirement();
  const genericOverlength = describeOverlengthLineOptions();
  return {
    ...base,
    tips: base.tips.map((tip) =>
      tip === genericLine
        ? describeLineLengthRequirement(ctx)
        : tip === genericOverlength
          ? describeOverlengthLineOptions(ctx)
          : tip
    ),
  };
}

// A phone can keep the guide in place on rotation and push some or all
// of the board above the screen. Only recover a board that was visible beside it.
function visibleLocalBoard() {
  const board = document.querySelector<HTMLElement>('[data-local-game] .game-table-board');
  if (!board || getComputedStyle(board).position !== 'sticky') return null;
  const { top, bottom } = board.getBoundingClientRect();
  return top >= 0 && bottom <= window.innerHeight ? board : null;
}

function restoreLocalBoard(sideBoard: HTMLElement | null) {
  const board =
    sideBoard ?? document.querySelector<HTMLElement>('[data-local-game] .game-table-board');
  if (!board?.isConnected || isSidebarPlaybackBlocked()) return;
  // Leave the page alone if the player has scrolled on to scores or tools.
  const guide = board.closest('.game-table')?.querySelector('.game-table-guide');
  if (!guide || guide.getBoundingClientRect().bottom <= 0) return;

  const pinned = getComputedStyle(board).position === 'sticky';
  if (!sideBoard) {
    // Help can open upright and close with the board pinned beside a
    // scrolled guide. Check the layout at dismissal as well as at opening.
    const turn =
      (pinned || window.matchMedia('(width < 35rem)').matches) &&
      guide.querySelector('[data-phase="ring_placement"], [data-phase="movement"]');
    const marked = board.querySelector(
      '.decision-pulse-capture, .decision-pulse-elimination, .decision-pulse-territory'
    );
    if (!turn && !marked) return;
  }

  if (pinned) {
    // Even on the first placement, reading Help can leave the opponent's
    // score beside the board instead of the current player's instruction.
    if (window.matchMedia('(width < 64rem)').matches && guide.getBoundingClientRect().top < 0) {
      guide.scrollIntoView({ block: 'start', behavior: 'instant' });
    }
  } else if (board.getBoundingClientRect().top < 0) {
    board.scrollIntoView({ block: 'start', behavior: 'instant' });
  }
}

/**
 * Overlay component that displays teaching content for game concepts.
 * Used during analysis, replay, or when players need help understanding a mechanic.
 */
export function TeachingOverlay({
  focusRequest,
  openingGuard,
  topic,
  isOpen,
  onClose,
  position = 'center',
  className = '',
  weirdStateOverlayContext,
  boardType,
  numPlayers,
  rulesOptions,
}: TeachingOverlayProps) {
  const effectiveBoardType = boardType ?? weirdStateOverlayContext?.boardType;
  const effectiveNumPlayers = numPlayers ?? weirdStateOverlayContext?.numPlayers;
  const content = useMemo(
    () =>
      getTeachingContent(topic, {
        boardType: effectiveBoardType,
        numPlayers: effectiveNumPlayers,
        rulesOptions,
      }),
    [topic, effectiveBoardType, effectiveNumPlayers, rulesOptions]
  );

  const relatedScenarios: TeachingScenarioMetadata[] = useMemo(() => {
    const concepts = TOPIC_RULES_CONCEPTS[topic];
    if (!concepts || concepts.length === 0) {
      return [];
    }
    return TEACHING_SCENARIOS.filter(
      (scenario) =>
        concepts.includes(scenario.rulesConcept) && scenario.showInTeachingOverlay === true
    );
  }, [topic]);

  const [currentFlowId, setCurrentFlowId] = useState<string | null>(null);
  const [currentStepIndex, setCurrentStepIndex] = useState<number | null>(null);
  const [teachingFlowId, setTeachingFlowId] = useState<string | null>(null);

  const lastWeirdStateContextRef = useRef<WeirdStateOverlayContext | null>(null);
  const hasShownForSessionRef = useRef<string | null>(null);
  const hasDismissedForSessionRef = useRef<string | null>(null);
  const prevIsOpenRef = useRef(false);
  const titleId = useId();
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);

  // Reset local teaching-flow state whenever the overlay closes or the topic changes.
  useEffect(() => {
    setCurrentFlowId(null);
    setCurrentStepIndex(null);
    setTeachingFlowId(null);
  }, [isOpen, topic]);

  // Track the last non-null weird-state context so that dismiss events can still
  // be emitted even if the parent clears the prop before closing the overlay.
  useEffect(() => {
    if (weirdStateOverlayContext) {
      lastWeirdStateContextRef.current = weirdStateOverlayContext;
    }
  }, [weirdStateOverlayContext]);

  // Emit weird_state_overlay_shown / weird_state_overlay_dismiss lifecycle events
  // when the TeachingOverlay is used in a weird-state help context.
  useEffect(() => {
    const ctx = weirdStateOverlayContext ?? lastWeirdStateContextRef.current;
    const wasOpen = prevIsOpenRef.current;
    const nowOpen = isOpen;
    prevIsOpenRef.current = nowOpen;

    if (!ctx) {
      return;
    }

    if (nowOpen && ctx.overlaySessionId !== hasShownForSessionRef.current) {
      hasShownForSessionRef.current = ctx.overlaySessionId;
      void logRulesUxEvent({
        type: 'weird_state_overlay_shown',
        boardType: ctx.boardType,
        numPlayers: ctx.numPlayers,
        rulesContext: ctx.rulesContext,
        source: 'teaching_overlay',
        ...(ctx.weirdStateType !== undefined ? { weirdStateType: ctx.weirdStateType } : {}),
        reasonCode: ctx.reasonCode,
        ...(ctx.isRanked !== undefined ? { isRanked: ctx.isRanked } : {}),
        ...(ctx.isSandbox !== undefined ? { isSandbox: ctx.isSandbox } : {}),
        overlaySessionId: ctx.overlaySessionId,
      });
    }

    if (wasOpen && !nowOpen && ctx.overlaySessionId !== hasDismissedForSessionRef.current) {
      hasDismissedForSessionRef.current = ctx.overlaySessionId;
      void logRulesUxEvent({
        type: 'weird_state_overlay_dismiss',
        boardType: ctx.boardType,
        numPlayers: ctx.numPlayers,
        rulesContext: ctx.rulesContext,
        source: 'teaching_overlay',
        ...(ctx.weirdStateType !== undefined ? { weirdStateType: ctx.weirdStateType } : {}),
        reasonCode: ctx.reasonCode,
        ...(ctx.isRanked !== undefined ? { isRanked: ctx.isRanked } : {}),
        ...(ctx.isSandbox !== undefined ? { isSandbox: ctx.isSandbox } : {}),
        overlaySessionId: ctx.overlaySessionId,
      });
    }
  }, [isOpen, weirdStateOverlayContext]);

  // When opened from a weird-state surface, auto-select the first related
  // teaching step, preferring:
  //   1) An exact uxWeirdStateReasonCode match, then
  //   2) A rules-concept match for the provided rulesContext, then
  //   3) The first related scenario as a generic fallback.
  // In all cases we emit teaching_step_started for the chosen step.
  useEffect(() => {
    if (!isOpen) return;
    if (!weirdStateOverlayContext) return;
    if (currentFlowId || currentStepIndex != null) return;
    if (relatedScenarios.length === 0) return;

    const ctx = weirdStateOverlayContext;

    // 1) Prefer an exact reason-code match when available.
    let preferred: TeachingScenarioMetadata | undefined =
      relatedScenarios.find((scenario) => scenario.uxWeirdStateReasonCode === ctx.reasonCode) ??
      undefined;

    // 2) Otherwise fall back to a rules-context match derived from the
    //    scenario's rulesConcept (e.g. structural_stalemate, territory_mini_region).
    if (!preferred && ctx.rulesContext) {
      preferred = relatedScenarios.find(
        (scenario) => getRulesUxContextForTeachingScenario(scenario) === ctx.rulesContext
      );
    }

    // 3) Generic fallback: first related scenario for the topic.
    const fallback = preferred ?? relatedScenarios[0];
    if (!fallback) return;

    handleScenarioSelect(fallback, { isAuto: true });
  }, [isOpen, weirdStateOverlayContext, relatedScenarios, currentFlowId, currentStepIndex]);

  function handleScenarioSelect(
    scenario: TeachingScenarioMetadata,
    options: { isAuto?: boolean } = {}
  ) {
    const nextFlowId = scenario.flowId;
    const nextStepIndex = scenario.stepIndex;
    setCurrentFlowId(nextFlowId);
    setCurrentStepIndex(nextStepIndex);

    let flowId = teachingFlowId;
    if (!flowId || currentFlowId !== nextFlowId) {
      flowId = newTeachingFlowId();
      setTeachingFlowId(flowId);
    }

    const rulesContext = getRulesUxContextForTeachingScenario(scenario);
    const ctxForTeaching = weirdStateOverlayContext ?? lastWeirdStateContextRef.current;

    void logRulesUxEvent({
      type: 'teaching_step_started',
      source: 'teaching_overlay',
      boardType: scenario.recommendedBoardType,
      numPlayers: scenario.recommendedNumPlayers,
      ...(rulesContext ? { rulesContext } : {}),
      rulesConcept: scenario.rulesConcept,
      scenarioId: scenario.scenarioId,
      teachingFlowId: flowId,
      ...(ctxForTeaching?.overlaySessionId
        ? { overlaySessionId: ctxForTeaching.overlaySessionId }
        : {}),
      payload: {
        flowId: scenario.flowId,
        stepIndex: scenario.stepIndex,
        topic,
        startedAutomatically: options.isAuto === true,
      },
    });
  }

  const card = useRef<HTMLDivElement>(null);
  const sideBoard = useRef<HTMLElement | null>(null);
  useEffect(() => {
    sideBoard.current =
      isOpen && position !== 'center' && !focusRequest ? visibleLocalBoard() : null;
  }, [focusRequest, isOpen, position]);

  useEffect(() => {
    if (!isOpen || position === 'center' || !focusRequest) return;
    if (document.activeElement === focusRequest.opener && !isSidebarPlaybackBlocked()) {
      closeButtonRef.current?.focus();
    }
  }, [focusRequest, isOpen, position]);

  const dismiss = useCallback(
    (event?: MouseEvent) => {
      // This card is nonmodal. A player can already be back on the board.
      if (
        focusRequest &&
        card.current?.contains(document.activeElement) &&
        !isSidebarPlaybackBlocked()
      ) {
        focusRequest.opener.focus();
      } else if (event?.detail && !focusRequest) {
        restoreLocalBoard(sideBoard.current);
      }
      onClose(event);
    },
    [focusRequest, onClose]
  );

  useEffect(() => {
    if (!isOpen || position === 'center') return;

    const handleKeyDown = (e: KeyboardEvent) => {
      // A choice can require an answer even when it leaves Escape unhandled.
      if (
        e.key !== 'Escape' ||
        !isPlainKey(e) ||
        e.repeat ||
        e.keyCode === 229 ||
        isSidebarPlaybackBlocked()
      ) {
        return;
      }
      e.preventDefault();
      // A tap can leave focus on Help even if the phone never rotated.
      // Find this guide's board now. Only a sideways board was saved at open.
      const help =
        e.target instanceof HTMLElement && e.target.hasAttribute('data-turn-help')
          ? e.target
          : null;
      const board = help
        ?.closest('[data-local-game] .game-table')
        ?.querySelector<HTMLElement>('.game-table-board');
      if (
        !focusRequest &&
        help &&
        board?.isConnected &&
        window.matchMedia('(width < 35rem)').matches &&
        board.getBoundingClientRect().top < 0
      ) {
        const selected = board.querySelector<HTMLButtonElement>(
          'button[data-x][data-y][aria-pressed="true"]'
        );
        // Before the first placement, as with a jump, no stack may be selected.
        const boardChoice = help.closest(
          '[data-phase="ring_placement"], [data-phase="capture"], [data-phase="chain_capture"]'
        );
        const target =
          selected ?? (boardChoice && board.querySelector<HTMLElement>('.board-container'));
        if (target) {
          target.focus({ preventScroll: true });
          restoreLocalBoard(board);
        }
      }
      dismiss();
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, dismiss, position, focusRequest]);

  if (!isOpen || !content) return null;

  const cardClasses = `w-full min-w-0 max-w-md max-h-[85dvh] overflow-y-auto overscroll-contain wrap-anywhere rounded-2xl bg-raised text-ink shadow-2xl ${className}`;

  const cardBody = (
    <>
      <div className="p-[min(5vw,1.25rem)] sm:p-6">
        <h2 id={titleId} className="text-2xl leading-tight font-bold">
          {content.title}
        </h2>
        <p className="mt-2 text-lg leading-snug">{content.description}</p>
        <ul className="mt-4 list-disc space-y-2 pl-5 text-soft marker:text-line">
          {content.tips.map((tip) => (
            <li key={tip}>{tip}</li>
          ))}
        </ul>
      </div>
      <button
        ref={closeButtonRef}
        type="button"
        onKeyDown={preventHeldEnter}
        onClick={dismiss}
        aria-label="Close"
        className="sticky bottom-0 min-h-11 w-full border-t border-line bg-raised text-ink hover:bg-deep py-2 font-semibold"
      >
        Close
      </button>
    </>
  );

  if (position === 'center') {
    return (
      <Dialog
        isOpen={isOpen}
        onClose={onClose}
        labelledBy={titleId}
        initialFocusRef={closeButtonRef}
        overlayClassName="z-[60] items-center justify-center p-4"
        backdropClassName="bg-black/50 backdrop-blur-sm"
        className={cardClasses}
      >
        {cardBody}
      </Dialog>
    );
  }

  return (
    <div className="pointer-events-none fixed inset-x-4 bottom-4 z-30 flex justify-end">
      <div
        {...openingGuard}
        ref={card}
        className={`pointer-events-auto ${cardClasses}`}
        role="dialog"
        aria-labelledby={titleId}
      >
        {cardBody}
      </div>
    </div>
  );
}

/**
 * Hook to manage teaching overlay state
 */
export function useTeachingOverlay(owner?: object | string | null) {
  // On short screens the Close button can appear right under the tap that opened help.
  const { guard: openingGuard, guardDismiss: guardOpening } = usePressGuard();
  const [lesson, setLesson] = useState<{
    owner: typeof owner;
    focusRequest: TeachingOverlayProps['focusRequest'];
    topic: TeachingTopic;
  } | null>(null);

  // Discard the old card before rendering a different board, even if we later return.
  if (lesson && lesson.owner !== owner) setLesson(null);
  const currentTopic = lesson?.topic ?? null;
  const showTopic = (topic: TeachingTopic, event?: MouseEvent<HTMLButtonElement>) => {
    const focusRequest = event?.detail === 0 ? { opener: event.currentTarget } : undefined;
    guardOpening(() => setLesson({ owner, topic, focusRequest }))(event);
  };
  const hideTopic = () => setLesson(null);

  return {
    currentTopic,
    isOpen: currentTopic !== null,
    focusRequest: lesson?.focusRequest,
    openingGuard,
    showTopic,
    hideTopic,
  };
}

/**
 * Determine which teaching topic is relevant for a given move
 */
export function getTeachingTopicForMove(move: Move): TeachingTopic | null {
  if (move.type === 'line_formation') {
    return 'line_bonus';
  }
  if (move.type === 'territory_claim') {
    return 'territory';
  }

  const canonicalType = normalizeLegacyMoveType(move.type);
  switch (canonicalType) {
    case 'place_ring':
    case 'skip_placement':
      return 'ring_placement';
    case 'move_stack':
      return 'stack_movement';
    case 'overtaking_capture':
      return 'capturing';
    case 'continue_capture_segment':
      return 'chain_capture';
    case 'process_line':
    case 'choose_line_option':
      return 'line_bonus';
    case 'choose_territory_option':
    case 'eliminate_rings_from_stack':
    case 'skip_territory_processing':
      return 'territory';
    case 'forced_elimination':
      return 'forced_elimination';
    case 'recovery_slide':
    case 'skip_recovery':
      return 'recovery_action';
    default:
      return null;
  }
}

export const TEACHING_TOPICS = Object.keys(TEACHING_CONTENT) as TeachingTopic[];

const TEACHING_TOPIC_SET = new Set<string>(TEACHING_TOPICS);

export function parseTeachingTopic(value: string | null | undefined): TeachingTopic | null {
  if (!value) return null;
  if (!TEACHING_TOPIC_SET.has(value)) return null;
  return value as TeachingTopic;
}
