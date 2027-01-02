/**
 * Plays what happened on the board, one step at a time, between the game state
 * and the board. The game itself never waits for it: rules and input use the real
 * state, and touching the board finishes whatever is playing. Only the practice
 * page's own clock waits, while it shows a computer's move.
 */

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { GameState } from '../../shared/types/game';
import { remember, repeats } from '../utils/repeatPress';
import { boardPoints, territoryBySeat } from '../utils/boardScores';
import type { HUDViewModel } from '../adapters/gameViewModels';
import type { MoveAnimationData } from '../components/BoardView';
import { useAccessibility } from '../contexts/AccessibilityContext';
import {
  IDLE,
  advance,
  hurry,
  receive,
  settle,
  skipAhead,
  type BoardClaim,
  type BoardDeparture,
  type PlaybackOptions,
} from '../utils/boardPlayback';

/** A slide ends when the board says so. This is how long to wait for that. */
const SLIDE_GRACE_MS = 250;

export interface UseBoardPlaybackOptions {
  /** In practice the human clock waits while the computer's move is shown. */
  practice?: boolean;
  /** The game has a result, which waits until the last move has been shown. */
  over: boolean;
  /** False while the board shows something else, such as an earlier move. */
  enabled?: boolean;
  /** How much faster than normal to play. */
  rate?: number;
  /** Seats played at this screen. */
  localSeats: readonly number[];
  /** False while the connection is lost. Moves made meanwhile are not played. */
  connected?: boolean;
  /** A player here has to answer a question about the position. */
  asked?: boolean;
  /** With a clock: the longest a local player's turn may wait for the board. */
  turnLimitMs?: number | undefined;
  /** False when the game ended without a move. */
  endedByMove?: boolean;
}

export interface BoardPlayback {
  /** The state whose board and totals to draw. */
  shown: GameState | null;
  playing: boolean;
  /** Finish the animation before working with the actual position. */
  skipToLatest: (() => void) | undefined;
  /** Whose move is on show, or null when nothing is playing. */
  mover: number | null;
  /** The game is over but its last moves are still on show. */
  ending: boolean;
  animation: MoveAnimationData | undefined;
  claim: BoardClaim | undefined;
  leaving: BoardDeparture | undefined;
  /** The board reports that the stack in `animation` has arrived. */
  onAnimationComplete: () => void;
  /** Resolves once the first `moves` recorded moves have been shown. */
  whenShown: (moves: number) => Promise<void>;
}

const BOARD = '[data-testid="board-view"]';
const CONTROLS =
  'button, a[href], summary, label, input, select, textarea, [contenteditable]:not([contenteditable="false"]), [role="button"], [role="slider"]';
/** Controls that use more keys than Enter and Space. */
const TAKES_KEYS =
  'input:not([type="checkbox"]), select, textarea, [contenteditable], [role="slider"]';

const isModifier = (key: string) => ['Shift', 'Control', 'Alt', 'Meta', 'Tab'].includes(key);

/** Whether this press works a button, switch, link or field next to the board. */
const worksControl = ({ target }: Event, key?: string) => {
  if (!(target instanceof Element) || target.closest(BOARD)) return false;
  const control = target.closest(CONTROLS);
  if (!control) return false;
  return key === undefined || key === 'Enter' || key === ' ' || control.matches(TAKES_KEYS);
};

export function useBoardPlayback(
  state: GameState | null,
  {
    over,
    enabled = true,
    practice = false,
    rate = 1,
    localSeats,
    connected = true,
    asked = false,
    turnLimitMs,
    endedByMove = true,
  }: UseBoardPlaybackOptions
): BoardPlayback {
  const { effectiveReducedMotion } = useAccessibility();
  const motion = !effectiveReducedMotion;
  const [stored, setPlayback] = useState(IDLE);
  const options: PlaybackOptions = {
    practice,
    motion,
    rate,
    turnLimitMs,
    endedByMove,
    isLocal: (player) => localSeats.includes(player),
  };

  // Nobody is watching a hidden page, and browsers slow its timers down.
  const [hidden, setHidden] = useState(() => document.hidden);
  useEffect(() => {
    const onChange = () => setHidden(document.hidden);
    document.addEventListener('visibilitychange', onChange);
    return () => document.removeEventListener('visibilitychange', onChange);
  }, []);

  // Worked out while rendering, so the board never shows a result ahead of its move.
  let playback =
    enabled && connected && !hidden
      ? receive(stored, state, over, options)
      : settle(stored, state, over, !connected);
  if (asked && !over) playback = hurry(playback);

  // BoardView remembers the last arrival by ID. Undo can reuse even the
  // same game, move number and landing for a genuinely new flight.
  const [timeline, setTimeline] = useState(0);
  if (playback !== stored) {
    const previous = stored.latest;
    if (
      previous &&
      (state?.id !== previous.id || state.moveHistory.length < previous.moveHistory.length)
    ) {
      setTimeline(timeline + 1);
    }
    setPlayback(playback);
  }

  const { latest, steps, scale, trace } = playback;
  const head = steps.length > 0 ? steps[0] : undefined;
  const playing = head !== undefined;

  // The timer and the board can both report completion. Neither may
  // advance a replacement step that inherited the same move number.
  const finishStep = useCallback(() => {
    if (!head) return;
    setPlayback((p) => (p.steps[0] === head ? advance(p, head.id, { rate }) : p));
  }, [head, rate]);

  useEffect(() => {
    if (!head) return;
    const ms = head.ms * scale + (head.kind === 'slide' && motion ? SLIDE_GRACE_MS : 0);
    const timer = setTimeout(finishStep, ms);
    return () => clearTimeout(timer);
  }, [head, scale, finishStep, motion]);

  const onAnimationComplete = useCallback(() => {
    if (head?.kind !== 'slide' || !motion) return;
    finishStep();
  }, [head, finishStep, motion]);

  // Whoever is waiting for the board to catch up.
  const waiting = useRef(new Map<() => void, number>());
  const shownMoves = playing ? -1 : (latest?.moveHistory.length ?? 0);
  const shownMovesRef = useRef(shownMoves);
  const latestId = latest?.id ?? null;
  const latestMoves = latest?.moveHistory.length ?? 0;
  const timelineRef = useRef<{ id: string | null; moves: number }>({
    id: latestId,
    moves: latestMoves,
  });
  useEffect(() => {
    shownMovesRef.current = shownMoves;
    const prev = timelineRef.current;
    const timelineReset = latestId !== prev.id || latestMoves < prev.moves;
    timelineRef.current = { id: latestId, moves: latestMoves };
    for (const [resolve, moves] of waiting.current) {
      if (!timelineReset && shownMoves < moves) continue;
      waiting.current.delete(resolve);
      resolve();
    }
  }, [shownMoves, latestId, latestMoves]);
  useEffect(() => {
    const waiters = waiting.current;
    return () => {
      for (const resolve of waiters.keys()) resolve();
      waiters.clear();
    };
  }, []);
  const whenShown = useCallback(
    (moves: number) =>
      shownMovesRef.current >= moves
        ? Promise.resolve()
        : new Promise<void>((resolve) => waiting.current.set(resolve, moves)),
    []
  );

  // A press that skipped may pick up a stack, but whoever made it had not seen
  // where that stack can go: it never plays a move.
  const skipped = useRef(false);
  useEffect(() => {
    let lastSkip: ReturnType<typeof remember> = null;
    const onDown = (event: Event) => {
      if (event instanceof KeyboardEvent && (event.repeat || isModifier(event.key))) return;
      // A double tap to finish a move can reveal an area or paying stack under the
      // finger. Treat the repeat as part of the skip, even on a slow release.
      if (
        event instanceof MouseEvent &&
        repeats(lastSkip, event) &&
        event.target instanceof Element &&
        event.target.closest(`${BOARD} [data-scoring-choice]`)
      ) {
        skipped.current = true;
        event.stopPropagation();
        return;
      }
      lastSkip = null;
      skipped.current = false;
    };
    // The pointer goes down on the old position. By touchstart the new board may
    // already be visible, and starting its hold timer can place a ring without a click.
    const onGesture = (event: Event) => {
      if (!skipped.current || !(event.target instanceof Element) || !event.target.closest(BOARD)) {
        return;
      }
      if (event.type === 'click') {
        if (practice && !lastSkip && event instanceof MouseEvent) lastSkip = remember(event);
        // A second click may still be followed by dblclick on this same press.
        skipped.current = event instanceof MouseEvent && event.detail === 2;
        // The player can hide the move marks. Only a plain stack pickup is safe.
        if (event.target.closest('[data-stack-pickup]')) return;
      }
      if (event.type !== 'touchstart') event.preventDefault();
      event.stopPropagation();
    };
    const gestures = ['touchstart', 'contextmenu', 'click', 'dblclick'];
    window.addEventListener('pointerdown', onDown, true);
    window.addEventListener('keydown', onDown, true);
    for (const type of gestures) window.addEventListener(type, onGesture, true);
    return () => {
      window.removeEventListener('pointerdown', onDown, true);
      window.removeEventListener('keydown', onDown, true);
      for (const type of gestures) window.removeEventListener(type, onGesture, true);
    };
  }, [practice]);

  // Keep a press through normal animation steps, but not across a
  // correction that replaces the final position under the pointer.
  const endingStep = over ? steps[steps.length - 1] : undefined;
  const skip = useCallback(() => setPlayback(skipAhead), []);
  useEffect(() => {
    if (!playing) return;
    if (!over) {
      const onPress = (event: Event) => {
        if (!(event.target instanceof Element)) return;
        if (!event.target.closest(BOARD)) return;
        if (event instanceof KeyboardEvent) {
          if (isModifier(event.key)) return;
          // The keys that press a space.
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            event.stopPropagation();
          }
        } else {
          // Do not start a drag on the position that is about to disappear.
          event.stopPropagation();
          skipped.current = true;
        }
        skip();
      };
      window.addEventListener('pointerdown', onPress, true);
      window.addEventListener('keydown', onPress, true);
      return () => {
        window.removeEventListener('pointerdown', onPress, true);
        window.removeEventListener('keydown', onPress, true);
      };
    }
    // At the end a press anywhere skips ahead, except on a control: that does only
    // what it says. (Drawing the page again before a checkbox has handled its click
    // would even undo the click.) Wait for the release, or the result would open
    // under the press. The press that made the winning move does not count.
    let pressed = false;
    const onDown = (event: Event) => {
      const key = event instanceof KeyboardEvent ? event.key : undefined;
      pressed = !(key !== undefined && isModifier(key)) && !worksControl(event, key);
    };
    const onUp = () => {
      if (pressed) skip();
      pressed = false;
    };
    window.addEventListener('pointerdown', onDown, true);
    window.addEventListener('keydown', onDown, true);
    window.addEventListener('click', onUp, true);
    window.addEventListener('keyup', onUp, true);
    return () => {
      window.removeEventListener('pointerdown', onDown, true);
      window.removeEventListener('keydown', onDown, true);
      window.removeEventListener('click', onUp, true);
      window.removeEventListener('keyup', onUp, true);
    };
  }, [playing, over, endingStep, skip]);

  const slide = head?.slide;
  const animation = useMemo(() => {
    const move = slide ?? trace;
    if (!move) return undefined;
    return {
      ...move,
      id: `${timeline}:${move.id}`,
      ...(slide && { hopMs: (slide.hopMs ?? 0) * scale }),
    };
  }, [slide, trace, timeline, scale]);

  return {
    shown: head?.state ?? latest,
    skipToLatest: playing ? skip : undefined,
    playing,
    mover: head?.player ?? null,
    ending: playing && over,
    animation,
    claim: head?.claim && {
      ...head.claim,
      highlightMs: head.claim.highlightMs * scale,
      cellMs: head.claim.cellMs * scale,
    },
    leaving: head?.leaving && {
      ...head.leaving,
      staggerMs: head.leaving.staggerMs * scale,
      flightMs: head.leaving.flightMs * scale,
    },
    onAnimationComplete,
    whenShown,
  };
}

/** The players' panels with the totals the board has got to. */
export function withShownTotals<T extends Pick<HUDViewModel, 'players'>>(
  viewModel: T,
  shown: GameState | null
): T {
  if (!shown) return viewModel;
  const points = boardPoints(shown);
  const territory = territoryBySeat(shown);
  return {
    ...viewModel,
    players: viewModel.players.map((player) => {
      const index = shown.players.findIndex((p) => p.playerNumber === player.playerNumber);
      const seat = shown.players[index];
      const { points: _latest, ...identity } = player;
      if (!seat) return identity;
      return {
        ...identity,
        ...(points && { points: points[index] }),
        territorySpaces: territory.get(seat.playerNumber) ?? 0,
        ringStats: { ...player.ringStats, eliminated: seat.eliminatedRings ?? 0 },
      };
    }),
  };
}
