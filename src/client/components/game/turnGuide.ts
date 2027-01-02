import {
  isSquareBoard,
  positionToString,
  positionsEqual,
  type BoardState,
  type GamePhase,
  type GameState,
  type Move,
  type PlayerChoice,
  type Position,
  type RingEliminationChoice,
} from '../../../shared/types/game';
import { hasAnyRecoveryMove } from '../../../shared/engine/aggregates/RecoveryAggregate';
import {
  isEligibleForRecovery,
  playerControlsAnyStack,
} from '../../../shared/engine/playerStateHelpers';
import { storedKey } from '../../../shared/engine/positionKeys';
import { isDeparture } from '../../../shared/engine/departures';
import { groupLineDecisionOptions } from '../../../shared/engine/lineDecisionChoices';
import { formatPosition, formatWay } from '../../../shared/engine/notation';
import { claimCostsLastStack } from '../../utils/lastStack';
import type { RingToLeave } from '../../hooks/useRingToLeave';
import type { TeachingTopic } from '../TeachingOverlay';

/** An optional step a player may turn down, in the order they can come up. */
export type OptionalStep = 'placement' | 'capture' | 'territory' | 'recovery';

/** What to call the way out of each optional step. */
export const DECLINE_LABEL: Record<OptionalStep, string> = {
  placement: 'Skip placing',
  capture: "Don't jump",
  territory: 'Leave it for now',
  recovery: "Don't slide",
};

/** While the moves that ended the game are still being shown. */
export const LAST_MOVE_GUIDE = {
  title: 'The last move',
  text: 'The result follows. Click the board or press a key to skip ahead.',
  topic: null,
  onShow: undefined,
};

/** The same pause when the game ended without a move. */
export const GAME_ENDED_GUIDE = { ...LAST_MOVE_GUIDE, title: 'The game has ended' };

/** Whether someone won or drew by moving, not because a player left or ran out of time. */
export const endedByMove = (reason: string | undefined) =>
  !['resignation', 'timeout', 'abandonment'].includes(reason ?? '');

export interface TurnGuideInput {
  linePaymentWaived?: boolean;
  /** A loaded position has legal line moves but no pending prompt. */
  restoredLineMoves?: Move[];
  phase: GamePhase;
  actor: {
    name: string;
    /**
     * you: the one person at this screen. local: one of several people sharing
     * it. computer and remote: somebody this screen is waiting for.
     */
    kind: 'you' | 'local' | 'computer' | 'remote';
  };
  /** The decision the person at this screen has to make, if any. */
  choice?: PlayerChoice | null | undefined;
  /** Ordinary move marks can be hidden independently of payment and area highlights. */
  showValidTargets?: boolean;
  /** At least one legal placement exists. */
  canPlace: boolean;
  /** The player may move without placing first. */
  canMoveNow: boolean;
  /** A legal skip may lead to recovery even when no marker can slide. */
  canSlideInstead?: boolean;
  /** The stack that is picked, with what it can do from here. */
  picked?: ({ height: number } & LandingOptions) | null | undefined;
  /** Pressing the picked stack again puts another ring on it. */
  canAddRing?: boolean | undefined;
  /** What the stack will leave behind, from `describeLeaving`. */
  leaving?: string | null | undefined;
  /** The player's move is on its way to the server. */
  isSending?: boolean | undefined;
  /** The player has no stack to move and can only slide a marker. */
  mustSlide: boolean;
  /** The player may slide a marker, perhaps instead of moving a stack (RR-CANON-R110). */
  canSlide?: boolean;
  /** What a slide from the selected marker would cost. */
  slideCost?: 'ring' | 'strike' | 'lineChoice' | 'mixed';
  /** One of the offered jump landings would cost the top ring. */
  jumpOnMarker?: boolean;
  /** The stack in the middle of a chain of jumps, and what it can jump next. */
  chain?: { from: string; over: string[] } | null | undefined;
  /** What the player has to give up rings for, while the choice itself has yet to arrive. */
  owesRingsFor?: RingEliminationChoice['eliminationContext'];
  optionalStep?: OptionalStep | null | undefined;
  /** Why the marked areas can be claimed, from `whyClaimable`. */
  claimReason?: string | null | undefined;
  /** How many of the marked areas would cost the player their last stack. */
  lastStackClaims?: 'all' | 'some' | null | undefined;
  /** The player slid a marker this turn, so an area costs one buried ring (RR-CANON-R114). */
  claimAfterSlide?: boolean | undefined;
}

export interface TurnGuide {
  /** Unlike a line reward button, this choice requires a tap on the board. */
  linePayment?: boolean;
  title: string;
  text: string;
  topic: TeachingTopic | null;
}

// Leaving a ring behind can put a rival's ring on top before landing.
const markerCost = (leaving: TurnGuideInput['leaving']) =>
  leaving
    ? 'A marker removes the top ring of the stack that lands. It counts for you.'
    : 'Landing on a marker costs your top ring.';

const sentences = (...parts: Array<string | false | null | undefined>) =>
  parts.filter(Boolean).join(' ');

const listed = (names: string[]) =>
  names.length < 2
    ? names.join('')
    : `${names.slice(0, -1).join(', ')} or ${names[names.length - 1]}`;

function boardLabel(board: Pick<BoardState, 'type'>, position: Position): string {
  return formatPosition(position, {
    boardType: board.type,
    squareRankFromBottom: isSquareBoard(board.type),
  });
}

/** Which stack has to go on jumping, and over what. The board shows both, but not which is which. */
export function describeChain(moves: readonly Move[], board: BoardState): TurnGuideInput['chain'] {
  const jumps = moves.filter((move) => move.type === 'continue_capture_segment');
  const from = jumps[0]?.from;
  if (!from) return null;
  const name = (p: Position) => boardLabel(board, p);
  const over = new Set(
    jumps.flatMap((move) => (move.captureTarget ? [name(move.captureTarget)] : []))
  );
  return over.size > 0 ? { from: name(from), over: [...over] } : null;
}

function hasMarker(board: Pick<BoardState, 'type' | 'markers'>, to: Position) {
  return board.markers.has(storedKey(board.markers, to, board.type));
}

/** Whether the player can slide a marker and has no stack to move. */
export const hasOnlySlides = (moves: readonly { type?: string | undefined }[]): boolean =>
  moves.some(({ type }) => type === 'recovery_slide') &&
  moves.every(({ type }) => type === 'recovery_slide' || type === 'skip_recovery');

/** A single legal slide can go through without a payment dialog. Warn before the tap. */
export function describeRecovery(
  moves: readonly Move[],
  selected: Position | undefined
): Pick<TurnGuideInput, 'mustSlide' | 'canSlide' | 'slideCost'> {
  const canSlide = moves.some((move) => move.type === 'recovery_slide');
  const may = { mustSlide: hasOnlySlides(moves), canSlide };
  if (!canSlide || !selected) return may;
  const slides = moves.filter(
    (move) => move.type === 'recovery_slide' && move.from && positionsEqual(move.from, selected)
  );
  if (!slides.length) return may;
  const free = slides.filter((move) => move.recoveryOption === 2);
  if (free.length) {
    // An exact line has no free part, even beside a landing that has one.
    const everywhere = slides.every(({ to }) => free.some((move) => positionsEqual(move.to, to)));
    return { ...may, slideCost: everywhere ? 'lineChoice' : 'mixed' };
  }
  if (slides.some((move) => move.recoveryMode === 'stack_strike'))
    return { ...may, slideCost: 'strike' };
  return { ...may, slideCost: 'ring' };
}

/** A jump can be offered before the player selects anything. Use the actual landing choices. */
export function describeJumps(
  { board, currentPlayer, currentPhase }: GameState,
  moves: readonly Move[],
  choice?: PlayerChoice | null
): Pick<TurnGuideInput, 'chain' | 'jumpOnMarker'> {
  if (choice?.type === 'capture_direction') {
    return {
      jumpOnMarker: choice.options.some(({ landingPosition }) => hasMarker(board, landingPosition)),
    };
  }
  if (currentPhase !== 'capture' && currentPhase !== 'chain_capture') return {};
  const chain = currentPhase === 'chain_capture';
  const type = chain ? 'continue_capture_segment' : 'overtaking_capture';
  const jumps = moves.filter((move) => move.player === currentPlayer && move.type === type);
  return {
    chain: chain ? describeChain(jumps, board) : null,
    jumpOnMarker: jumps.some((move) => hasMarker(board, move.to)),
  };
}

/** What stays on the space of the chosen stack, and how to change that. */
export function describeLeaving(
  { leaves, stays, goes }: Pick<RingToLeave, 'leaves' | 'stays' | 'goes'>,
  player: number,
  nameOf: (player: number) => string,
  /** Pressing the stack puts another ring on it for now. */
  pressAddsRing: boolean
): string {
  const again = pressAddsRing ? 'hold down on the stack, or hold Shift' : 'press the stack again';
  if (!leaves || !stays) return `It leaves a marker. To leave a ring instead, ${again}.`;
  const owner = (stack: { controllingPlayer: number }) =>
    stack.controllingPlayer === player ? 'of yours' : `for ${nameOf(stack.controllingPlayer)}`;
  const oneColour = goes.rings.every((ring) => ring === stays.rings[0]);
  return sentences(
    `It leaves ${oneColour ? 'one ring' : `its ${leaves} ring`} behind, as a stack ${owner(stays)}.`,
    goes.controllingPlayer !== player && `Careful: the rest becomes a stack ${owner(goes)}.`,
    `To change that, ${pressAddsRing ? 'hold down on the stack' : 'press the stack again'}.`
  );
}

/** The picked stack: where it can go, whether it can grow, and what it leaves behind. */
export function describePicked(
  { board, currentPlayer }: Pick<GameState, 'board' | 'currentPlayer'>,
  nameOf: (player: number) => string,
  {
    selected,
    validTargets,
    validMoves,
    placementTargets,
    placement,
    ringToLeave,
  }: {
    selected: Position | undefined;
    validTargets: readonly Position[];
    validMoves?: readonly Move[];
    placementTargets: readonly Position[];
    /** The rings put down in this turn, while their number can still change. */
    placement: { current: number; counts: readonly number[] } | null;
    ringToLeave: RingToLeave | undefined;
  }
): Pick<TurnGuideInput, 'picked' | 'canAddRing' | 'leaving'> {
  if (!selected) return { picked: null };
  const stack = board.stacks.get(positionToString(selected));
  const canPlaceHere = placementTargets.some((to) => positionsEqual(to, selected));
  const pressAddsRing = placement
    ? placement.current < Math.max(...placement.counts)
    : canPlaceHere;
  return {
    picked: {
      height: stack?.stackHeight ?? 0,
      ...describeLandings(board, selected, validTargets, validMoves),
    },
    canAddRing: !!stack && !placement && canPlaceHere,
    leaving: ringToLeave && describeLeaving(ringToLeave, currentPlayer, nameOf, pressAddsRing),
  };
}

/** Name the person taking a turn on this screen. */
function opening(actor: TurnGuideInput['actor'], action: string): string {
  return `${actor.kind === 'you' ? 'Your turn' : actor.name}: ${action}`;
}

function forPayment(
  reason: RingEliminationChoice['eliminationContext'],
  single = false
): TurnGuide {
  const target = single ? 'Only the marked stack can pay.' : 'Press a marked stack.';
  switch (reason) {
    case 'territory':
      return {
        title: 'Pay for your territory',
        text: `${target} All your rings on top of it leave the board and count as rings you took out.`,
        topic: 'territory',
      };
    case 'forced':
      return {
        title: 'You are stuck',
        text: `None of your stacks can move. ${target} All your rings on top of it leave the board.`,
        topic: 'forced_elimination',
      };
    case 'recovery':
      return {
        title: 'Pay with a buried ring',
        text: `${target} One of your rings inside it leaves the board and counts as one you took out.`,
        topic: 'recovery_action',
      };
    default:
      return {
        linePayment: true,
        title: 'Pay for your line',
        text: `${target} Its top ring leaves the board and counts as one you took out.`,
        topic: 'line_bonus',
      };
  }
}

function forChoice(
  choice: PlayerChoice | { type: 'line_order' | 'line_reward_option' },
  optional: boolean,
  {
    claimReason,
    jumpOnMarker,
    leaving,
    lastStackClaims,
    claimAfterSlide,
    linePaymentWaived,
    showValidTargets,
  }: TurnGuideInput
): TurnGuide {
  switch (choice.type) {
    case 'line_order':
      return {
        title: 'You made more than one line',
        text: 'Choose which line becomes your territory first.',
        topic: 'line_bonus',
      };
    case 'line_reward_option':
      return {
        title: 'Take all or part?',
        text: linePaymentWaived
          ? 'You made an extra-long line. You control no stacks, so you can take all or part for free.'
          : 'You made an extra-long line. Give up a ring to take it all as territory, or take part for free.',
        topic: 'line_bonus',
      };
    case 'ring_elimination':
      return forPayment(choice.eliminationContext, choice.options.length === 1);
    case 'region_order':
      return {
        title: optional ? 'You can claim an area' : 'Claim an area',
        text: sentences(
          claimReason,
          'Press a marked area to make it your territory.',
          claimAfterSlide
            ? 'You pay with one of your rings inside a stack outside it.'
            : 'You pay with the rings you have on top of one stack outside it.',
          lastStackClaims === 'all' && 'Careful: paying takes your last stack.',
          lastStackClaims === 'some' && 'Careful: some of these areas cost you your last stack.'
        ),
        topic: 'territory',
      };
    case 'capture_direction':
      return {
        title: 'Choose where to land',
        text: sentences(
          showValidTargets === false || jumpOnMarker
            ? 'Choose where to land beyond the stack. You take its top ring.'
            : 'Press a marked space. You take the top ring of the stack you jump.',
          jumpOnMarker && markerCost(leaving)
        ),
        topic: 'capturing',
      };
  }
}

// Players with a stack can move it directly. Those with only buried rings
// need an explicit way to skip into recovery while still holding rings (R110).
export function recoverySkip(state: GameState, moves: readonly Move[] | null) {
  if (state.currentPhase !== 'ring_placement' || !moves?.length) return;
  const skip = moves.find((m) => m.type === 'skip_placement' && m.player === state.currentPlayer);
  if (!skip || !moves.some((m) => m.type === 'place_ring' && m.player === state.currentPlayer))
    return;
  return isEligibleForRecovery(state, state.currentPlayer) ? skip : undefined;
}

export function describePlacement(state: GameState, moves: readonly Pick<Move, 'type'>[]) {
  const skip = moves.some((move) => move.type === 'skip_placement');
  const canMoveNow = skip && playerControlsAnyStack(state.board, state.currentPlayer);
  return {
    canPlace: moves.some((move) => move.type === 'place_ring'),
    canMoveNow,
    canSlideInstead: skip && !canMoveNow && hasAnyRecoveryMove(state, state.currentPlayer),
  };
}

/** The one thing the player should do next, in plain words. */
export function getTurnGuide(input: TurnGuideInput): TurnGuide {
  const { actor, phase, choice, picked, optionalStep, canPlace, canMoveNow, mustSlide } = input;

  if (actor.kind === 'computer') {
    return { title: `${actor.name} is thinking`, text: '', topic: null };
  }
  if (actor.kind === 'remote') {
    return { title: `Waiting for ${actor.name}`, text: '', topic: null };
  }

  if (choice) {
    const guide = forChoice(choice, optionalStep === 'territory', input);
    // A choice of landings does not make continuing a chain optional.
    if (choice.type === 'capture_direction' && phase === 'chain_capture') {
      return { ...guide, topic: 'chain_capture' };
    }
    return guide;
  }
  if (input.owesRingsFor) return forPayment(input.owesRingsFor);

  if (input.isSending) return { title: 'Sending your move', text: '', topic: null };

  const marks = input.showValidTargets !== false;
  const landing = marks ? 'a marked space' : 'a landing space';
  if (phase === 'chain_capture') {
    const action = input.chain
      ? sentences(
          `Your stack on ${input.chain.from} has to jump again, over ${listed(input.chain.over)}.`,
          marks && !input.jumpOnMarker
            ? 'Press a marked space to land there.'
            : 'Choose where to land after the jump.',
          input.leaving
        )
      : `Once you start, you jump until there is nothing left to take. Press ${landing}.`;
    return {
      title: 'Keep jumping',
      text: sentences(action, input.jumpOnMarker && markerCost(input.leaving)),
      topic: 'chain_capture',
    };
  }
  if (phase === 'capture') {
    return {
      title: optionalStep ? 'You can jump a stack' : 'Jump a stack',
      text: sentences(
        input.jumpOnMarker
          ? 'Press beyond the stack to take its top ring.'
          : `Press ${landing} to jump over a stack and take its top ring.`,
        input.jumpOnMarker && markerCost(input.leaving),
        input.leaving
      ),
      topic: 'capturing',
    };
  }
  if (phase === 'line_processing') {
    if (input.restoredLineMoves && input.restoredLineMoves.length > 1) {
      // Several free ranges can belong to just one long line.
      const groups = groupLineDecisionOptions(input.restoredLineMoves);
      const type = groups.length > 1 ? 'line_order' : 'line_reward_option';
      return forChoice({ type }, false, input);
    }
    return {
      title: 'You made a line',
      text: 'It becomes your territory.',
      topic: 'line_bonus',
    };
  }
  if (phase === 'territory_processing') {
    return {
      title: 'You sealed off an area',
      text: 'It can become your territory.',
      topic: 'territory',
    };
  }
  if (phase === 'forced_elimination') {
    return {
      title: 'You are stuck',
      text: 'None of your stacks can move, so you lose the rings you have on top of one of them.',
      topic: 'forced_elimination',
    };
  }

  if (mustSlide || input.slideCost) {
    if (!picked && !input.slideCost) {
      return {
        title: opening(actor, 'slide a marker'),
        text: 'You have no stack to move, but you can still slide one of your markers.',
        topic: 'recovery_action',
      };
    }
    return {
      title:
        input.slideCost && input.slideCost !== 'lineChoice'
          ? 'Slide costs 1 ring'
          : 'Slide one space',
      text: sentences(
        marks ? 'Press a marked space next to your marker.' : 'Choose a space next to your marker.',
        input.slideCost === 'lineChoice'
          ? 'Take part of a longer line for free or pay one buried ring for a whole line.'
          : input.slideCost === 'mixed'
            ? 'A slide costs one buried ring, unless it makes a longer line and you take part of it for free.'
            : input.slideCost && 'A slide costs one buried ring.',
        input.slideCost === 'strike' &&
          'Landing on a stack also uses up your marker and removes the top ring of that stack.'
      ),
      topic: 'recovery_action',
    };
  }

  if (picked) {
    if (!picked.canLand) {
      if (input.canAddRing) {
        return {
          title: 'Press it again to add a ring',
          text: `Your ring goes on top, so the stack is yours to move. Or ${marks ? 'press any other marked space' : 'place a ring elsewhere'}.`,
          topic: 'ring_placement',
        };
      }
      if (phase === 'ring_placement' && canPlace) {
        return {
          title: 'That stack cannot move',
          text: marks
            ? 'Press a marked space to place a ring instead.'
            : 'Place a ring elsewhere instead.',
          topic: 'ring_placement',
        };
      }
      return {
        title: 'That stack cannot move',
        text: 'Pick another one.',
        topic: 'stack_movement',
      };
    }
    const details = sentences(
      picked.canLandOnMarker && markerCost(input.leaving),
      input.leaving,
      input.canAddRing && 'To add a ring instead, press the stack again.'
    );
    // Undo can hand the board back to someone mid-turn, without a placement prompt.
    const sharedMove = actor.kind === 'local' && phase === 'movement';
    const over = picked.jumpOnlyOver;
    if (over) {
      const single = over.length === 1;
      const target = single ? `over ${over[0]}` : 'a stack';
      const press = marks ? 'Press a marked space' : 'Press a space in a straight line';
      return {
        title: sharedMove ? opening(actor, `jump ${target}`) : `Jump ${target}`,
        text: sentences(
          `${press} beyond ${single ? 'it' : listed(over)} to take the top ring.`,
          picked.height > 2 && `Travel at least ${picked.height} spaces from your start.`,
          details
        ),
        topic: 'capturing',
      };
    }
    const move = `move ${picked.height} or more spaces`;
    return {
      title: sharedMove ? opening(actor, move) : `Now ${move}`,
      text: sentences(
        marks ? 'Press a marked space.' : 'Choose a landing in a straight line from your stack.',
        picked.canJump && 'Jumping over a stack takes its top ring.',
        details
      ),
      topic: 'stack_movement',
    };
  }

  if (phase === 'ring_placement' && canPlace) {
    if (optionalStep === 'placement') {
      return {
        title: opening(actor, 'place a ring'),
        text: sentences(
          marks ? 'Press a marked space.' : 'Choose where to place a ring.',
          input.canSlideInstead
            ? 'Or skip placing to slide a marker.'
            : 'If you skip placing, there is no marker move.'
        ),
        topic: 'recovery_action',
      };
    }
    return canMoveNow
      ? {
          title: opening(actor, 'place a ring or move a stack'),
          text: sentences(
            marks ? 'Press a marked space to add rings there.' : 'Choose where to add rings.',
            'To move instead, press a stack with your ring on top.'
          ),
          topic: 'ring_placement',
        }
      : {
          title: opening(actor, 'place a ring'),
          text: marks
            ? 'Press any marked space. Then you move that stack.'
            : 'Choose where to place your ring. Then move that stack.',
          topic: 'ring_placement',
        };
  }

  if (input.canSlide) {
    return {
      title: opening(actor, 'pick a stack or a marker'),
      text: 'You can move any stack with your ring on top. Or slide one of your markers, which costs one buried ring.',
      topic: 'recovery_action',
    };
  }
  return {
    title: opening(actor, 'pick a stack'),
    text: 'You can move any stack with your ring on top.',
    topic: 'stack_movement',
  };
}

const listNames = (names: string[]) =>
  names.length > 1 ? `${names.slice(0, -1).join(', ')} and ${names[names.length - 1]}` : names[0];
/** "you have", "Robin has", "Robin and Sam have". */
const namesHave = (names: string[]) =>
  `${listNames(names).replace(/^You\b/, 'you')} ${names.length > 1 || names[0] === 'You' ? 'have' : 'has'}`;

/**
 * Who is missing from a walled-off area, which is what makes it claimable
 * (RR-CANON-R142): somebody with rings on the board has no stack inside.
 *
 * That is easy to miss, above all when a player's rings are all buried,
 * because then every walled-off area counts.
 */
export function whoIsMissing(
  board: Pick<BoardState, 'stacks'>,
  area: readonly Position[] | undefined,
  nameOf: (player: number) => string
): string | null {
  if (!area?.length) return null;
  const onBoard = new Set<number>();
  const withStack = new Set<number>();
  for (const stack of board.stacks.values()) {
    stack.rings.forEach((player) => onBoard.add(player));
    withStack.add(stack.controllingPlayer);
  }
  const inside = new Set(
    area.flatMap((space) => board.stacks.get(positionToString(space))?.controllingPlayer ?? [])
  );
  const missing = [...onBoard].filter((player) => !inside.has(player)).sort((a, b) => a - b);
  // Not claimable by these rules, so the board must have moved on.
  if (missing.length === 0) return null;
  if (inside.size === 0) return 'nobody has a stack inside';
  const absent = missing.filter((player) => withStack.has(player)).map(nameOf);
  const buried = missing.filter((player) => !withStack.has(player)).map(nameOf);
  return [
    absent.length > 0 && `${namesHave(absent)} no stack inside`,
    buried.length > 0 && `${namesHave(buried)} only buried rings`,
  ]
    .filter(Boolean)
    .join(' and ');
}

/** Why the marked areas can be claimed, in one sentence. */
export function whyClaimable(
  board: Pick<BoardState, 'stacks'>,
  areas: ReadonlyArray<readonly Position[]>,
  nameOf: (player: number) => string
): string | null {
  const reasons = new Set(areas.map((area) => whoIsMissing(board, area, nameOf)));
  if (reasons.size === 0 || reasons.has(null)) return null;
  if (reasons.size > 1) {
    return 'A walled-off area can be claimed when somebody with rings on the board has no stack inside.';
  }
  const [reason] = reasons;
  return areas.length === 1
    ? `This area can be claimed: it is walled off and ${reason}.`
    : `These areas can be claimed: they are walled off and ${reason}.`;
}

/** The areas a territory choice offers, without the way out. */
export function areasOnOffer(choice: PlayerChoice | null | undefined): Position[][] {
  if (choice?.type !== 'region_order') return [];
  return choice.options
    .filter((option) => option.regionId !== 'skip' && option.size > 0)
    .map((option) => option.spaces ?? []);
}

/** Whether paying for the areas on offer takes the player's last stack. */
export function describeClaimCost(
  state: GameState,
  areas: ReadonlyArray<readonly Position[]>
): TurnGuideInput['lastStackClaims'] {
  const costly = areas.filter((area) => claimCostsLastStack(state, area)).length;
  if (costly === 0) return null;
  return costly === areas.length ? 'all' : 'some';
}

interface LandingOptions {
  canLand: boolean;
  canJump: boolean;
  canLandOnMarker: boolean;
  /** Stacks to jump over, only when this stack has no ordinary move. */
  jumpOnlyOver?: string[];
}

/** What the landings on offer involve, so the guide only names costs that apply. */
export function describeLandings(
  board: Pick<BoardState, 'stacks' | 'markers' | 'type' | 'edges'>,
  from: Position,
  landings: readonly Position[],
  moves?: readonly Move[]
): LandingOptions {
  const options = {
    canLand: landings.length > 0,
    canLandOnMarker: landings.some((to) => hasMarker(board, to)),
  };
  // A joined board can offer a move and a jump to the same square. Use the
  // engine's routes when available, including the direction across the edge.
  if (board.edges === 'joined' && moves && landings.length) {
    const destinations = new Set(landings.map(positionToString));
    const routes = moves.filter(
      (move) =>
        (move.type === 'move_stack' || move.type === 'overtaking_capture') &&
        move.from &&
        positionsEqual(move.from, from) &&
        destinations.has(positionToString(move.to))
    );
    if (routes.length) {
      const jumps = routes.filter((move) => move.type === 'overtaking_capture');
      const labels = jumps.flatMap((move) =>
        move.captureTarget && move.direction
          ? [boardLabel(board, move.captureTarget) + formatWay(move)]
          : []
      );
      const covered = new Set(routes.map((move) => positionToString(move.to)));
      return {
        ...options,
        canJump: jumps.length > 0,
        ...(covered.size === destinations.size &&
          labels.length === routes.length && {
            jumpOnlyOver: [...new Set(labels)],
          }),
      };
    }
  }

  const jumpedStack = (to: Position) => {
    const delta = [to.x - from.x, to.y - from.y, (to.z ?? 0) - (from.z ?? 0)];
    const distance = Math.max(...delta.map(Math.abs));
    for (let step = 1; step < distance; step += 1) {
      const [x, y, z] = delta.map((d, axis) => {
        const start = [from.x, from.y, from.z ?? 0][axis];
        return start + (d / distance) * step;
      });
      const between = from.z === undefined ? { x, y } : { x, y, z };
      if (board.stacks.has(positionToString(between))) return between;
    }
    return null;
  };
  // Occupied cells hide their labels. Point from the picked stack as well.
  const label = (target: Position) => {
    const x = target.x - from.x;
    const y = target.y - from.y;
    // In the hex layout x is the row and each row shifts right by half a cell.
    const direction = isSquareBoard(board.type)
      ? { x: Math.sign(x), y: Math.sign(y) }
      : { x: Math.sign(y + x / 2), y: Math.sign(x) };
    return boardLabel(board, target) + formatWay({ direction });
  };
  // Without route information, a joined board cannot prove a jump is forced.
  const targets = landings.map(jumpedStack).filter((target) => target !== null);
  const onlyJumps =
    board.edges !== 'joined' && targets.length > 0 && targets.length === landings.length;
  return {
    ...options,
    canJump: targets.length > 0,
    ...(onlyJumps && {
      jumpOnlyOver: [...new Set(targets.map(label))],
    }),
  };
}

const plural = (n: number, one: string, many: string) => (n === 1 ? one : many);

/**
 * What the previous player did on their last turn, in one sentence.
 *
 * On a crowded board it is easy to miss what the computer just did, and a turn
 * can hold a placement, a move, several jumps, a line and a claim. Anyone who
 * has left since then is named as well.
 */
export function describeLastTurn(
  moves: readonly Move[],
  actingPlayer: number,
  nameOf: (player: number) => string
): string | null {
  let end = moves.length - 1;
  // The engine notes the steps a player has to pass over, such as placing with no rings left.
  while (end >= 0 && moves[end].player === actingPlayer && moves[end].type.startsWith('no_')) {
    end -= 1;
  }
  const gone: string[] = [];
  const left = new Set<number>();
  while (end >= 0 && (isDeparture(moves[end].type) || left.has(moves[end].player))) {
    const { player, type } = moves[end];
    if (isDeparture(type)) {
      left.add(player);
      gone.unshift(
        `${nameOf(player)} ${type === 'timeout' ? 'ran out of time' : 'left the game'}.`
      );
    }
    // The rest of an unfinished turn went with the player.
    end -= 1;
  }
  const say = (turn?: string) => [...(turn ? [turn] : []), ...gone].join(' ') || null;
  // R180 leaves colour two to play, but the person who chose the swap now
  // owns colour one. Once colour two replies, describe that reply as usual.
  if (moves[end]?.type === 'swap_sides') return say(`${nameOf(1)} swapped colours.`);

  // Once the player has begun their own turn, the last one is old news.
  if (end < 0 || moves[end].player === actingPlayer) return say();
  const player = moves[end].player;
  let start = end;
  while (start > 0 && moves[start - 1].player === player) start -= 1;
  const turn = moves.slice(start, end + 1);
  const has = (...types: Move['type'][]) => turn.some((move) => types.includes(move.type));
  const count = (...types: Move['type'][]) =>
    turn.filter((move) => types.includes(move.type)).length;

  const placed = turn
    .filter((move) => move.type === 'place_ring')
    .reduce((sum, move) => sum + (move.placementCount ?? 1), 0);
  const recovery = turn.find((move) => move.type === 'recovery_slide');
  const jumps = count('overtaking_capture', 'continue_capture_segment');
  const ringsLeft = turn.filter((move) => move.leaves).length;
  const lines = count('process_line', 'choose_line_option') > 0;
  const did = [
    placed > 0 && `placed ${placed} ${plural(placed, 'ring', 'rings')}`,
    has('move_stack') && 'moved a stack',
    recovery &&
      (recovery.recoveryMode === 'stack_strike'
        ? 'sacrificed a marker and a buried ring to remove a top ring'
        : 'slid a marker'),
    has('skip_recovery') && 'declined recovery',
    jumps > 0 && `jumped ${jumps} ${plural(jumps, 'stack', 'stacks')}`,
    ringsLeft > 0 && `left ${ringsLeft} ${plural(ringsLeft, 'ring', 'rings')} behind`,
    lines && 'made a line',
    has('choose_territory_option') && 'claimed an area',
    has('forced_elimination') && 'got stuck and lost rings',
  ].filter((part): part is string => !!part);

  if (did.length === 0) {
    const passed = has('skip_placement') && has('no_movement_action');
    return say(
      `${nameOf(player)} ${passed ? 'skipped placing and had no move left' : 'could not move'}.`
    );
  }
  const last = did.pop();
  return say(`${nameOf(player)} ${did.length ? `${did.join(', ')} and ${last}` : last}.`);
}
