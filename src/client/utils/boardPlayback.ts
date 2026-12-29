/**
 * Turns the difference between two game states into the steps a person watches:
 * the stack slides, the board rests on the position it reached, claimed spaces
 * fill one by one, and rings that are out leave for their player's total.
 *
 * Display only. Every step carries a complete position to draw, so a step can be
 * dropped at any time and the board still ends on the real state.
 */

import type { GameState, Move, Position, RingStack } from '../../shared/types/game';
import { positionToString, stringToPosition } from '../../shared/types/game';
import { processTurn } from '../../shared/engine/orchestration/turnOrchestrator';
import { splitStack } from '../../shared/engine/leaveRing';
import { moveMatchKey } from '../../shared/engine/serviceMove';
import type { MoveAnimationData } from '../components/BoardView';
import { usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import { boardPoints, sameBoardPoints, samePlaybackOwners, sameTerritory } from './boardScores';
import { positionlessMoveLabel } from './moveTypeLabels';

/** Spaces a player is taking, in the order they fill. */
export interface BoardClaim {
  id: string;
  cells: readonly Position[];
  player: number;
  /** How long the area is marked before the first space fills. */
  highlightMs: number;
  /** Time between one space and the next. */
  cellMs: number;
}

/** Rings on their way from the board to a player's total. */
export interface BoardDeparture {
  id: string;
  rings: readonly { from: Position; color: number; creditedTo: number }[];
  /** Time between one ring and the next. */
  staggerMs: number;
  flightMs: number;
}

export interface PlaybackStep {
  id: string;
  /** hold: waiting to hear how the turn ends. rest: the final position. */
  kind: 'hold' | 'slide' | 'place' | 'pause' | 'claim' | 'leave' | 'rest';
  /** The position and totals on show during this step. */
  state: GameState;
  ms: number;
  /** Which recorded move this step belongs to. */
  move: number;
  player: number;
  /** In the turn that ended the game: how much slower than normal to play this. */
  finalScale?: number;
  /** In a turn that newer ones wait for: how much of its normal time it gets. */
  catchUp?: number;
  slide?: MoveAnimationData;
  claim?: BoardClaim;
  leaving?: BoardDeparture;
}

export interface Playback {
  latest: GameState | null;
  over: boolean;
  /** steps[0] is on show. With none, the board shows the latest state. */
  steps: readonly PlaybackStep[];
  /** Stretches the time of the step on show: 2 is half speed. */
  scale: number;
  /** Below 1 when the steps have to fit in `turnLimitMs`. */
  rush: number;
  /** Out of touch with the game. The next state is news, not something to watch. */
  away: boolean;
  /** The last move that finished, kept for its trace. */
  trace: MoveAnimationData | null;
}

export interface PlaybackOptions {
  /** In practice the human clock waits while the computer's move is shown. */
  practice?: boolean;
  /** False keeps the pauses and leaves out everything that moves. */
  motion: boolean;
  /** Someone at this screen plays this seat and saw their own ring go down. */
  isLocal: (player: number) => boolean;
  /** How much faster than normal to play. */
  rate: number;
  /** Once it is a local player's turn, their clock runs: show the rest within this. */
  turnLimitMs?: number | undefined;
  /** False when nobody moved to end the game: someone resigned, left or ran out of time. */
  endedByMove?: boolean | undefined;
}

export const IDLE: Playback = {
  latest: null,
  over: false,
  steps: [],
  scale: 1,
  rush: 1,
  away: false,
  trace: null,
};

/** How long the final position stays up before the result. */
export const REST_MS = 1800;
const HOLD_MS = 150;
const PLACE_MS = 320;
const SETTLE_MS = 250;
const FILL_TOTAL_MS = 1800;
const LEAVE_TOTAL_MS = 1200;
const FLIGHT_MS = 750;
/** What a turn claims and costs should not take longer than this to show. */
const AFTERMATH_MS = 4500;
/** The turn that ended the game takes no longer than this, slides and all. */
const FINAL_TURN_MS = 6000;
/** Of that, the most for a chain of captures. */
const FINAL_SLIDES_MS = 4000;
/** More turns than this in one update is a catch-up, not something to watch. */
const MAX_TURNS_PER_UPDATE = 4;
const MAX_TURNS_WAITING = 6;
/** Turns that a newer one waits for take no longer than this together. */
const BEHIND_MS = 3000;
/** The same when the newest turn ended the game. */
const BEHIND_AT_END_MS = 1500;

const SLIDES =
  /^(move_|build_stack|overtaking_capture|continue_capture|chain_capture|recovery_slide)/;

type Board = GameState['board'];

const isVisible = (move: Move) => !positionlessMoveLabel(move.type);

/** How many times the move passes to another player, counting the first. */
const countTurns = (moves: readonly { player: number }[]) =>
  moves.filter((move, i) => i === 0 || move.player !== moves[i - 1].player).length;

const eliminated = (state: GameState) =>
  state.players.reduce((sum, player) => sum + (player.eliminatedRings ?? 0), 0);

/** `state` with one or both totals still as they were in `earlier`. */
function withTotalsOf(
  state: GameState,
  earlier: GameState,
  fields: readonly ('eliminatedRings' | 'territorySpaces')[]
): GameState['players'] {
  return state.players.map((player) => {
    const before = earlier.players.find((p) => p.playerNumber === player.playerNumber);
    if (!before) return player;
    const kept = { ...player };
    for (const field of fields) kept[field] = before[field];
    return kept;
  });
}

const makeStack = (position: Position, rings: number[]): RingStack => {
  const other = rings.findIndex((ring) => ring !== rings[0]);
  return {
    position,
    rings,
    stackHeight: rings.length,
    capHeight: other < 0 ? rings.length : other,
    controllingPlayer: rings[0],
  };
};

// A server update may already contain the points from the entire turn.
// Reveal those only when the last claim or payment has finished playing.
function beforeCredit(before: GameState, after: GameState): GameState {
  if (!usesMultiplierScoring(after)) return after;
  const { turnPoints: _later, ...frame } = after;
  const points = boardPoints(before, after.players);
  if (!points) return frame;
  return {
    ...frame,
    turnPoints: { points, ringsAtTurnStart: before.turnPoints?.ringsAtTurnStart ?? 0 },
  };
}

/** The rings of `before`, from the top, that `after` no longer has. */
function missingRings(before: readonly number[], after: readonly number[]): number[] {
  let kept = 0;
  return before.filter((ring) => {
    if (kept < after.length && ring === after[kept]) {
      kept++;
      return false;
    }
    return true;
  });
}

/** Spaces spread out from one corner of the area, like something poured. */
function inFillOrder(cells: readonly Position[]): Position[] {
  const [first] = [...cells].sort((a, b) =>
    a.z === undefined ? a.y - b.y || a.x - b.x : a.x - b.x || a.y - b.y
  );
  const distance = (p: Position) =>
    p.z === undefined || first.z === undefined
      ? Math.hypot(p.x - first.x, p.y - first.y)
      : Math.max(Math.abs(p.x - first.x), Math.abs(p.y - first.y), Math.abs(p.z - first.z));
  return [...cells].sort((a, b) => distance(a) - distance(b));
}

const hopTime = (from: Position, to: Position) =>
  Math.min(
    950,
    440 +
      60 *
        Math.max(
          Math.abs(to.x - from.x),
          Math.abs(to.y - from.y),
          Math.abs((to.z ?? 0) - (from.z ?? 0))
        )
  );

/**
 * What one recorded move looks like, from the state before it to the state after.
 * With `arrived` its stack has been seen to move, and only what followed is new.
 */
function stepsForMove(
  before: GameState,
  after: GameState,
  move: Move,
  index: number,
  { motion, isLocal }: PlaybackOptions,
  arrived = false
): PlaybackStep[] {
  const steps: PlaybackStep[] = [];
  const add = (step: Omit<PlaybackStep, 'id' | 'move' | 'player'>) =>
    steps.push({
      ...step,
      id: `${after.id}:${index}:${steps.length}`,
      move: index,
      player: move.player,
    });
  const a = before.board;
  const b = after.board;
  const { from, to } = move;
  const fromKey = from && positionToString(from);
  const toKey = to && positionToString(to);
  const isRecovery = move.type === 'recovery_slide';
  const animation = {
    id: `${after.id}:${index}`,
    playerNumber: move.player,
  };

  const claimed = [...b.collapsedSpaces].filter(([key]) => !a.collapsedSpaces.has(key));
  const outCount = eliminated(after) - eliminated(before);
  const slides =
    !arrived && !!from && !!fromKey && !!toKey && fromKey !== toKey && SLIDES.test(move.type);

  // Rings out, with the space each one leaves from.
  const out: { from: Position; color: number }[] = [];
  // The position the move reached, before it claims or costs anything.
  let reached: Board = a;

  if (slides) {
    const stood = isRecovery ? undefined : a.stacks.get(fromKey);
    const split = stood && move.leaves && splitStack(stood, move.leaves);
    const carried = isRecovery
      ? undefined
      : (split?.goes.rings ?? stood?.rings ?? b.stacks.get(toKey)?.rings);
    const stacks = new Map(b.stacks);
    const markers = new Map(b.markers);
    const collapsedSpaces = new Map(b.collapsedSpaces);
    for (const [key] of claimed) {
      collapsedSpaces.delete(key);
      const marker = a.markers.get(key);
      if (marker && !(isRecovery && key === fromKey)) markers.set(key, marker);
    }
    if (isRecovery && !a.stacks.has(toKey)) {
      markers.set(toKey, { player: move.player, position: to, type: 'regular' });
    }
    if (outCount > 0 && isRecovery) {
      for (const [key, stack] of a.stacks) {
        const lost = missingRings(stack.rings, b.stacks.get(key)?.rings ?? []);
        if (lost.length > 0) stacks.set(key, stack);
        out.push(...lost.map((color) => ({ from: stack.position, color })));
      }
    } else if (outCount > 0 && carried) {
      // Landing on a marker costs rings from the top of the stack that landed.
      const lost = carried.slice(0, outCount);
      stacks.set(toKey, makeStack(to, [...lost, ...(b.stacks.get(toKey)?.rings ?? [])]));
      out.push(...lost.map((color) => ({ from: to, color })));
    }
    // After a gap in the updates, a stack shown here may have gone on and left a marker.
    for (const key of stacks.keys()) markers.delete(key);
    reached = { ...b, stacks, markers, collapsedSpaces };

    const underWay = { ...a, stacks: new Map(a.stacks), markers: new Map(a.markers) };
    if (split) underWay.stacks.set(fromKey, split.stays);
    else underWay.stacks.delete(fromKey);
    const left = b.markers.get(fromKey);
    if (isRecovery) underWay.markers.delete(fromKey);
    else if (left) underWay.markers.set(fromKey, left);
    const ms = hopTime(from, to);
    add({
      kind: 'slide',
      state: {
        ...beforeCredit(before, after),
        players: withTotalsOf(after, before, ['eliminatedRings', 'territorySpaces']),
        board: motion ? underWay : reached,
      },
      ms: motion ? ms : SETTLE_MS,
      slide: {
        ...animation,
        type: move.captureTarget ? 'capture' : 'move',
        from,
        to,
        ...(move.direction && { direction: move.direction }),
        hopMs: ms,
        ...(carried ? { rings: carried } : { asMarker: true }),
      },
    });
  } else if (move.type === 'place_ring' && to) {
    if (!isLocal(move.player)) {
      add({
        kind: 'place',
        state: after,
        ms: PLACE_MS,
        slide: { ...animation, type: 'place', to },
      });
    }
  } else if (outCount > 0) {
    for (const [key, stack] of a.stacks) {
      const lost = missingRings(stack.rings, b.stacks.get(key)?.rings ?? []);
      out.push(...lost.map((color) => ({ from: stack.position, color })));
    }
  }

  if (claimed.length === 0 && out.length === 0) return steps;

  // Spaces taken in passing go quicker than an area or a line.
  const inPassing = slides && !isRecovery;
  let shown: GameState = {
    ...beforeCredit(before, after),
    players: withTotalsOf(after, before, ['eliminatedRings', 'territorySpaces']),
    board: reached,
  };
  add({ kind: 'pause', state: shown, ms: inPassing ? 250 : 600 });

  for (const player of new Set(claimed.map(([, owner]) => owner))) {
    const mine = claimed.filter(([, owner]) => owner === player);
    const cells = inFillOrder(mine.map(([key]) => stringToPosition(key)));
    const cellMs = motion ? Math.min(inPassing ? 120 : 160, FILL_TOTAL_MS / cells.length) : 0;
    const highlightMs = inPassing ? 250 : 550;
    add({
      kind: 'claim',
      state: shown,
      ms: highlightMs + cellMs * cells.length + 220,
      claim: { id: `${after.id}:${index}:${player}`, cells, player, highlightMs, cellMs },
    });
    const board = {
      ...shown.board,
      markers: new Map(shown.board.markers),
      collapsedSpaces: new Map(shown.board.collapsedSpaces),
    };
    for (const [key, owner] of mine) {
      board.markers.delete(key);
      board.collapsedSpaces.set(key, owner);
    }
    shown = { ...shown, board };
  }
  shown = { ...shown, players: withTotalsOf(after, before, ['eliminatedRings']) };

  if (out.length > 0) {
    const credits = after.players.flatMap((player) => {
      const was = before.players.find((p) => p.playerNumber === player.playerNumber);
      const gained = (player.eliminatedRings ?? 0) - (was?.eliminatedRings ?? 0);
      return Array<number>(Math.max(0, gained)).fill(player.playerNumber);
    });
    if (motion) {
      const staggerMs = Math.min(170, LEAVE_TOTAL_MS / out.length);
      add({
        kind: 'leave',
        state: { ...shown, board: b },
        ms: staggerMs * (out.length - 1) + FLIGHT_MS,
        leaving: {
          id: `${after.id}:${index}:out`,
          rings: out.map((ring, i) => ({
            ...ring,
            creditedTo: credits[i] ?? credits[0] ?? move.player,
          })),
          staggerMs,
          flightMs: FLIGHT_MS,
        },
      });
    } else {
      add({ kind: 'pause', state: shown, ms: SETTLE_MS });
    }
  }
  add({ kind: 'pause', state: after, ms: SETTLE_MS });
  return steps;
}

/**
 * A turn can claim several areas and pay for each. One pause between them is
 * enough, and a long list plays faster so that nobody waits for it.
 */
function tighten(steps: readonly PlaybackStep[], allowExtraTime: boolean): PlaybackStep[] {
  const kept = steps.flatMap((step, i) => {
    const next = steps[i + 1];
    const last = steps[i - 1];
    if (step.kind !== 'pause') return [step];
    if (next?.kind === 'pause' && next.move !== step.move) return [];
    return last?.kind === 'pause' && last.move !== step.move
      ? [{ ...step, ms: SETTLE_MS }]
      : [step];
  });
  const total = kept.reduce((sum, step) => sum + (step.slide ? 0 : step.ms), 0);
  // Give a second claim its own time to fill and show the rings leaving.
  // Double the usual budget once, keeping the existing minimum duration scale.
  const several = allowExtraTime && kept.filter((step) => step.claim).length > 1;
  const limit = several ? 2 * AFTERMATH_MS : AFTERMATH_MS;
  const factor = Math.max(0.2, Math.min(1, limit / total));
  if (factor === 1) return kept;
  return kept.map((step) => {
    if (step.slide) return step;
    const { claim, leaving } = step;
    return {
      ...step,
      ms: step.ms * factor,
      ...(claim && {
        claim: {
          ...claim,
          highlightMs: claim.highlightMs * factor,
          cellMs: claim.cellMs * factor,
        },
      }),
      ...(leaving && {
        leaving: {
          ...leaving,
          staggerMs: leaving.staggerMs * factor,
          flightMs: leaving.flightMs * factor,
        },
      }),
    };
  });
}

const isMidTurn = ({ gameStatus, currentPhase }: GameState) =>
  gameStatus === 'active' &&
  (currentPhase === 'line_processing' || currentPhase === 'territory_processing');

const looksLike = (a: GameState, b: GameState) =>
  a.board.stacks.size === b.board.stacks.size &&
  a.board.markers.size === b.board.markers.size &&
  [...a.board.stacks].every(
    ([key, stack]) => b.board.stacks.get(key)?.rings.join() === stack.rings.join()
  ) &&
  eliminated(a) === eliminated(b) &&
  sameTerritory(a, b);

/** `before` already has this stack away from where the move takes it. */
function hasArrived({ board }: GameState, { type, from }: Move): boolean {
  if (!from || !SLIDES.test(type)) return false;
  const key = positionToString(from);
  return type === 'recovery_slide' ? !board.markers.has(key) : !board.stacks.has(key);
}

/**
 * Before a server asks which line, area or stack, it sends the board with the move
 * made but not yet recorded. Work out what moved from the two boards.
 */
function stepsToQuestion(
  before: GameState,
  after: GameState,
  options: PlaybackOptions
): PlaybackStep[] {
  if (!isMidTurn(after) || looksLike(before, after)) return [];
  const player = before.currentPlayer;
  const a = before.board;
  const b = after.board;
  const left = [...a.stacks.values()].filter(({ position, controllingPlayer }) => {
    const key = positionToString(position);
    return (
      controllingPlayer === player &&
      !b.stacks.has(key) &&
      (b.markers.get(key)?.player === player || b.collapsedSpaces.has(key))
    );
  });
  const landed = [...b.stacks.values()].filter(
    (stack) => !a.stacks.has(positionToString(stack.position))
  );
  // A last ring that lands on a marker goes out, and takes the marker with it.
  const gone = [...a.markers.values()].filter(({ position }) => {
    const key = positionToString(position);
    return !b.markers.has(key) && !b.stacks.has(key) && !b.collapsedSpaces.has(key);
  });
  const [end] = landed.length === 0 && gone.length === 1 ? gone : landed;
  const lowered = [...a.stacks.values()].filter(
    ({ position, rings }) =>
      (b.stacks.get(positionToString(position))?.rings.length ?? 0) < rings.length
  );
  // In a recovery a marker moves, sometimes into a line that is taken at once. Or it
  // strikes a stack, which loses its top ring. The ring that pays for it was buried.
  const struck = lowered.filter(
    ({ position, rings }) =>
      (b.stacks.get(positionToString(position))?.rings ?? []).join() === rings.slice(1).join()
  );
  const recovered = [...b.markers.keys(), ...b.collapsedSpaces.keys()].filter(
    (key) => !a.markers.has(key) && !a.collapsedSpaces.has(key) && !a.stacks.has(key)
  );
  let move = { type: 'move_stack', player } as Move;
  if (left.length === 1 && landed.length <= 1 && end) {
    const jumped = lowered.find((stack) => stack !== left[0]);
    move = { ...move, from: left[0].position, to: end.position };
    if (jumped) {
      move = { ...move, type: 'overtaking_capture', captureTarget: jumped.position };
    }
  } else if (left.length === 0 && landed.length === 0 && gone.length === 1) {
    const ends =
      recovered.length > 0
        ? recovered.map(stringToPosition)
        : (struck.length === 1 ? struck : lowered).map(({ position }) => position);
    if (ends.length === 1) {
      move = { ...move, type: 'recovery_slide', from: gone[0].position, to: ends[0] };
    }
  }
  // Half a place on, so that it stays apart from the move that is recorded next.
  return stepsForMove(before, after, move, before.moveHistory.length - 0.5, options);
}

/** Everything that happened between two states of one game. */
function stepsBetween(
  before: GameState,
  after: GameState,
  over: boolean,
  options: PlaybackOptions
): PlaybackStep[] {
  const start = before.moveHistory.length;
  const moves = after.moveHistory.slice(start);
  const visible = moves.filter(isVisible);
  if (visible.length === 0 || countTurns(visible) > MAX_TURNS_PER_UPDATE) return [];
  const indexOf = (move: Move) => start + moves.indexOf(move);
  const arrived = hasArrived(before, visible[0]);
  if (arrived && looksLike(before, after)) return [];
  if (visible.length === 1) {
    return stepsForMove(before, after, visible[0], indexOf(visible[0]), options, arrived);
  }

  // One update can hold a whole turn. Play it through the rules to see each stage.
  // If the board was sent halfway, continue after the last move it already has.
  const first = arrived ? moves.indexOf(visible[0]) + 1 : 0;
  for (let from = first; from === first || (arrived && from < moves.length); from++) {
    const steps = replay(before, moves, from, options);
    if (steps) {
      const extraTime =
        options.practice === true &&
        options.motion &&
        options.rate === 1 &&
        !over &&
        options.turnLimitMs === undefined &&
        countTurns(visible) === 1 &&
        after.players.some((p) => p.playerNumber === visible[0].player && p.type === 'ai');
      return tighten(steps, extraTime);
    }
  }
  const last = [...visible].reverse().find((move) => SLIDES.test(move.type)) ?? visible[0];
  return stepsForMove(before, after, last, indexOf(last), options, arrived && last === visible[0]);

  function replay(from: GameState, all: readonly Move[], skip: number, opts: PlaybackOptions) {
    const steps: PlaybackStep[] = [];
    let state = { ...from, moveHistory: [...from.moveHistory, ...all.slice(0, skip)] };
    try {
      all.slice(skip).forEach((move, i) => {
        const { nextState } = processTurn(state, move, {
          skipAutoLineProcessing: true,
          skipSingleTerritoryAutoProcess: true,
          recordedReplay: true,
        });
        if (isVisible(move)) {
          steps.push(...stepsForMove(state, nextState, move, start + skip + i, opts));
        }
        // What a move may cost is read from the moves before it, so keep the record.
        state =
          nextState.moveHistory.length > state.moveHistory.length
            ? nextState
            : { ...nextState, moveHistory: [...state.moveHistory, move] };
      });
    } catch {
      return null;
    }
    // Only verify individual owners on replay. A correction at the same
    // move number is not evidence of an unrecorded recovery slide.
    if (!looksLike(state, after) || !samePlaybackOwners(state, after)) return null;
    if (!usesMultiplierScoring(from) || boardPoints(from)) return steps;
    // processTurn can rebuild the moves from a partial snapshot, but it
    // starts missing totals at zero. Only the next actual update knows them.
    return steps.map((step) => {
      const { turnPoints: _inferred, ...frame } = step.state;
      return { ...step, state: frame };
    });
  }
}

/** The first recorded move of the turn that ended the game. */
function finalTurnStart({ moveHistory }: GameState): number {
  let i = moveHistory.length - 1;
  while (i >= 0 && !isVisible(moveHistory[i])) i--;
  const player = moveHistory[i]?.player;
  while (i > 0 && moveHistory[i - 1].player === player) i--;
  return Math.max(0, i);
}

/**
 * The winning move plays at half speed. The rest of its turn does too if there is
 * time, and otherwise goes faster to keep the whole turn within the limit.
 */
function slowDown(steps: readonly PlaybackStep[], start: number): PlaybackStep[] {
  const final = steps.filter((step) => step.move >= start && step.kind !== 'rest');
  const slides = final.filter((step) => step.slide);
  const winning = slides[slides.length - 1] as PlaybackStep | undefined;
  const chain = slides.slice(0, -1);
  const others = final.filter((step) => !step.slide);
  const time = (some: readonly PlaybackStep[]) => some.reduce((sum, step) => sum + step.ms, 0);
  const fit = (some: readonly PlaybackStep[], ms: number) =>
    some.length > 0 ? Math.min(2, ms / time(some)) : 2;

  const winningMs = 2 * (winning?.ms ?? 0);
  const chainScale = fit(chain, FINAL_SLIDES_MS - winningMs);
  const otherScale = fit(others, FINAL_TURN_MS - winningMs - chainScale * time(chain));
  return steps.map((step) => {
    if (!final.includes(step)) return step;
    const scale = step === winning ? 2 : step.slide ? chainScale : otherScale;
    return { ...step, finalScale: scale };
  });
}

/**
 * Keep the turns before the newest one short, however much there is to show in them.
 * The step on show keeps its speed. Of the others, the oldest are dropped first.
 */
function catchUp(
  steps: PlaybackStep[],
  shown: PlaybackStep | undefined,
  over: boolean
): PlaybackStep[] {
  const { player } = steps[steps.length - 1];
  const newest = steps.map((step) => step.player !== player).lastIndexOf(true) + 1;
  const begun = steps[0] === shown ? 1 : 0;
  let older = steps.slice(begun, newest);
  if (older.length === 0) return steps;
  const limit = over ? BEHIND_AT_END_MS : BEHIND_MS;
  const time = () => older.reduce((sum, step) => sum + step.ms, 0);
  while (time() > limit * 2.5 && countTurns(older) > 1) {
    older = older.slice(older.findIndex((step) => step.player !== older[0].player));
  }
  const scale = Math.min(1, limit / time());
  return [
    ...steps.slice(0, begun),
    ...older.map((step) => ({ ...step, catchUp: scale })),
    ...steps.slice(newest),
  ];
}

type Pace = Pick<PlaybackOptions, 'rate'>;

function withPace(playback: Playback, { rate }: Pace): Playback {
  const [head] = playback.steps;
  let scale = 1;
  if (head && head.kind !== 'rest' && head.kind !== 'hold') {
    scale =
      head.finalScale ??
      Math.min(
        playback.rush,
        head.catchUp ?? 1,
        1 / (rate * (1 + 0.6 * Math.max(0, countTurns(playback.steps) - 2)))
      );
  }
  return { ...playback, scale };
}

// Reconnects can replace earlier actions while keeping the same last landing
// or bookkeeping move. Only animate a continuation of the displayed history.
function continuesHistory(previous: readonly Move[], next: readonly Move[]): boolean {
  if (next === previous) return true;
  if (next.length < previous.length) return false;
  try {
    for (let i = previous.length - 1; i >= 0; i--) {
      const a = previous[i];
      const b = next[i];
      if (!a || !b) return false;
      if (a === b) continue;
      if (a.type !== b.type || moveMatchKey(a) !== moveMatchKey(b)) return false;
    }
    return true;
  } catch {
    // If an old action cannot be compared, show the current board immediately.
    return false;
  }
}

function finalPause(state: GameState): PlaybackStep {
  return {
    id: `${state.id}:rest`,
    kind: 'rest',
    state,
    ms: REST_MS,
    move: state.moveHistory.length,
    player: 0,
  };
}

/** Take in a new state. Anything but the same game going forward starts over. */
export function receive(
  playback: Playback,
  state: GameState | null,
  over: boolean,
  options: PlaybackOptions
): Playback {
  const { latest } = playback;
  if (state === latest && over === playback.over) return playback;
  const settled: Playback = { ...IDLE, latest: state, over };
  if (!state || !latest || state.id !== latest.id || (playback.over && !over)) return settled;
  const count = latest.moveHistory.length;
  if (playback.away) return settled;
  if (!continuesHistory(latest.moveHistory, state.moveHistory)) {
    // Don't animate an abandoned turn. Still show the corrected final
    // position before opening the result, unless that pause already ended.
    return over && (!playback.over || playback.steps.length > 0)
      ? { ...settled, steps: [finalPause(state)] }
      : settled;
  }

  const added =
    state.moveHistory.length > count
      ? stepsBetween(latest, state, over, options)
      : over
        ? []
        : stepsToQuestion(latest, state, options);

  // A reconnect can repair the board or scores without changing the move
  // record. Keep real moves into questions and ordinary clock updates.
  if (
    playback.steps.length > 0 &&
    state.moveHistory.length === count &&
    added.length === 0 &&
    (!looksLike(latest, state) ||
      !samePlaybackOwners(latest, state) ||
      !sameBoardPoints(latest, state))
  ) {
    return over ? { ...settled, steps: [finalPause(state)] } : settled;
  }

  const waiting = playback.steps.filter((step) => step.kind !== 'hold');
  const wasHeld = waiting.length < playback.steps.length;
  let steps = [...waiting, ...added];
  if (countTurns(steps) > MAX_TURNS_WAITING) {
    const { player } = steps[steps.length - 1];
    const from = steps.map((step) => step.player !== player).lastIndexOf(true);
    steps = steps.slice(from + 1);
  }
  if (added.length > 0) steps = catchUp(steps, playback.steps[0], over);
  if (over && !playback.over) {
    // Half speed is for watching the movement. Without any, the pauses stay short.
    if (options.motion && options.endedByMove !== false) {
      // The step on show keeps the speed it began with.
      const begun = steps[0] === playback.steps[0] ? steps.slice(0, 1) : [];
      steps = [...begun, ...slowDown(steps.slice(begun.length), finalTurnStart(state))];
    }
    steps.push(finalPause(state));
  }

  // A turn arrives in parts. Whether it wins the game comes last, and the whole
  // turn plays at half speed if it does, so give the rest a moment to arrive.
  const idle = playback.steps.length === 0 || wasHeld;
  const midTurn = !over && isMidTurn(state);
  if (idle && midTurn && steps.length > 0 && !options.isLocal(state.currentPlayer)) {
    const shown = wasHeld ? playback.steps[0].state : latest;
    steps.unshift({
      id: `${state.id}:${state.moveHistory.length}:hold`,
      kind: 'hold',
      state: shown,
      ms: HOLD_MS,
      move: steps[0].move,
      player: steps[0].player,
    });
  }

  // My clock runs as soon as it is my turn, so the rest may not take long.
  let rush = added.length > 0 ? 1 : playback.rush;
  const { turnLimitMs } = options;
  if (added.length > 0 && turnLimitMs && !over && options.isLocal(state.currentPlayer)) {
    const time = () => steps.reduce((sum, step) => sum + step.ms, 0);
    while (time() > turnLimitMs * 2.5 && countTurns(steps) > 1) {
      steps = steps.slice(steps.findIndex((step) => step.player !== steps[0].player));
    }
    rush = Math.min(1, turnLimitMs / time());
  }

  const next: Playback = { ...playback, latest: state, over, steps, rush };
  return steps[0] === playback.steps[0] ? next : withPace(next, options);
}

/** A chain of jumps leaves one trace, from where it began. */
function traceOf(step: PlaybackStep, earlier: MoveAnimationData | null): MoveAnimationData | null {
  const { slide } = step;
  if (!slide) return earlier;
  const continues =
    slide.type === 'capture' &&
    earlier?.type === 'capture' &&
    earlier.playerNumber === slide.playerNumber &&
    !!earlier.from &&
    !!slide.from &&
    positionToString(earlier.to) === positionToString(slide.from);
  return {
    ...slide,
    settled: true,
    ...(continues && {
      from: earlier.from,
      intermediatePositions: [...(earlier.intermediatePositions ?? []), earlier.to],
    }),
  };
}

/** Go on to the next step, if `id` is still the one on show. */
export function advance(playback: Playback, id: string, pace: Pace): Playback {
  const [head, ...steps] = playback.steps;
  if (head?.id !== id) return playback;
  return withPace({ ...playback, steps, trace: traceOf(head, playback.trace) }, pace);
}

/** Jump to the real position. At the end of a game that is the final position first. */
export function skipAhead(playback: Playback): Playback {
  const { steps } = playback;
  if (steps.length === 0) return playback;
  const trace = steps.reduce((earlier, step) => traceOf(step, earlier), playback.trace);
  const last = steps[steps.length - 1];
  const resting = last.kind === 'rest' && steps.length > 1;
  return { ...playback, steps: resting ? [last] : [], scale: 1, trace };
}

/** The player has to answer a question about this position. Leave at most its last slide. */
export function hurry(playback: Playback): Playback {
  const { steps } = playback;
  const slide = [...steps].reverse().find((step) => step.kind === 'slide');
  if (steps.length === 0 || (steps.length === 1 && steps[0] === slide)) return playback;
  const passed = slide ? steps.slice(0, steps.indexOf(slide)) : steps;
  const trace = passed.reduce((earlier, step) => traceOf(step, earlier), playback.trace);
  return { ...playback, steps: slide ? [slide] : [], trace, scale: 1 };
}

/** Show `state` as it is: looking back, a replay, a hidden page or a lost connection. */
export function settle(
  playback: Playback,
  state: GameState | null,
  over: boolean,
  away = false
): Playback {
  return playback.latest === state &&
    playback.over === over &&
    playback.away === away &&
    playback.steps.length === 0
    ? playback
    : { ...IDLE, latest: state, over, away };
}
