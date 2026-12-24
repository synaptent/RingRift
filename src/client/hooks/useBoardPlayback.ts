/**
 * Plays what happened on the board, one step at a time, between the game state
 * and the board. The game itself never waits for it: rules, clocks and input all
 * use the real state, and touching the board finishes whatever is playing.
 */

import { useCallback, useEffect, useRef, useState } from 'react';
import type { GameState } from '../../shared/types/game';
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

/** Pressing one of these spaces plays a move or answers a question. */
const ACTS = '.valid-move-cell, [data-decision-highlight]';

const isModifier = (key: string) => ['Shift', 'Control', 'Alt', 'Meta', 'Tab'].includes(key);

export function useBoardPlayback(
  state: GameState | null,
  {
    over,
    enabled = true,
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
  if (playback !== stored) setPlayback(playback);

  const { latest, steps, scale, trace } = playback;
  const head = steps.length > 0 ? steps[0] : undefined;
  const playing = head !== undefined;

  useEffect(() => {
    if (!head) return;
    const ms = head.ms * scale + (head.kind === 'slide' && motion ? SLIDE_GRACE_MS : 0);
    const timer = setTimeout(() => setPlayback((p) => advance(p, head.id, { rate })), ms);
    return () => clearTimeout(timer);
  }, [head, scale, rate, motion]);

  const onAnimationComplete = useCallback(() => {
    if (head?.kind !== 'slide' || !motion) return;
    setPlayback((p) => advance(p, head.id, { rate }));
  }, [head, rate, motion]);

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
    const onDown = () => {
      skipped.current = false;
    };
    const onClick = (event: Event) => {
      if (!skipped.current) return;
      skipped.current = false;
      if (!(event.target instanceof Element) || !event.target.closest(ACTS)) return;
      event.preventDefault();
      event.stopPropagation();
    };
    window.addEventListener('pointerdown', onDown, true);
    window.addEventListener('click', onClick, true);
    return () => {
      window.removeEventListener('pointerdown', onDown, true);
      window.removeEventListener('click', onClick, true);
    };
  }, []);

  useEffect(() => {
    if (!playing) return;
    const skip = () => setPlayback(skipAhead);
    if (!over) {
      const onPress = (event: Event) => {
        if (!(event.target instanceof Element)) return;
        if (!event.target.closest('[data-testid="board-view"]')) return;
        if (event instanceof KeyboardEvent) {
          if (isModifier(event.key)) return;
          // The keys that press a space.
          if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            event.stopPropagation();
          }
        } else {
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
    // At the end any press skips ahead. Wait for it to be released, or the result
    // would open under it. The press that made the winning move does not count.
    let pressed = false;
    const onDown = (event: Event) => {
      pressed = !(event instanceof KeyboardEvent && isModifier(event.key));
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
  }, [playing, over]);

  return {
    shown: head?.state ?? latest,
    playing,
    ending: playing && over,
    animation: head?.slide
      ? { ...head.slide, hopMs: (head.slide.hopMs ?? 0) * scale }
      : (trace ?? undefined),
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
  return {
    ...viewModel,
    players: viewModel.players.map((player) => {
      const seat = shown?.players.find((p) => p.playerNumber === player.playerNumber);
      return seat
        ? {
            ...player,
            territorySpaces: seat.territorySpaces ?? 0,
            ringStats: { ...player.ringStats, eliminated: seat.eliminatedRings ?? 0 },
          }
        : player;
    }),
  };
}
