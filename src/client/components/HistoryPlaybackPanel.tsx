/**
 * HistoryPlaybackPanel - Playback controls for stepping through game move history
 *
 * This panel provides controls for scrubbing through the move history of a loaded
 * game (fixture/scenario). Unlike ReplayPanel which loads from the database API,
 * this works with locally-loaded games that have a move history.
 */

import {
  useCallback,
  useEffect,
  useEffectEvent,
  useImperativeHandle,
  useLayoutEffect,
  useRef,
  useState,
  type ChangeEvent,
  type MouseEvent,
  type Ref,
  type RefObject,
} from 'react';
import { createPortal } from 'react-dom';
import {
  isScrubberSeek,
  isSidebarPlaybackBlocked,
  shouldHandlePlaybackKey,
} from '../utils/playbackShortcuts';
import { usePlaybackPress } from '../hooks/usePositionAction';
import { schedulePlaybackStep } from '../utils/playbackTimer';
import { Button } from './ui/Button';
import { captureFocusReturn, isInTopDialog } from './ui/Dialog';

export interface HistoryPlaybackPanelProps {
  /** Total number of moves in the history */
  totalMoves: number;
  /** Current move index being viewed (0 = initial state, totalMoves = final state) */
  currentMoveIndex: number;
  /** Whether currently viewing historical state (vs live game) */
  isViewingHistory: boolean;
  /** Callback to change the viewed move index */
  onMoveIndexChange: (index: number) => void;
  /** The player chose a frame, toggled playback or returned to live play. Excludes timer ticks. */
  onManualNavigation?: (() => void) | undefined;
  /** Callback to exit history view and return to live game */
  onExitHistoryView: () => void;
  /** A tap can return to the board while a keyboard user stays at the scrubber. */
  onPointerReturn?: ((event: MouseEvent<HTMLButtonElement>) => void) | undefined;
  /** Callback to enter history view mode */
  onEnterHistoryView: () => void;
  /** Whether the panel should be visible (show when there's history) */
  visible?: boolean;
  /**
   * Whether underlying snapshots exist for history playback. When false,
   * the panel renders in a disabled state with a hint instead of allowing
   * scrubbing that cannot change the board state.
   */
  hasSnapshots?: boolean;
  /** Finished games have no live position to return to. */
  reviewOnly?: boolean;
  /** Show the board for a pointer jump to an endpoint or a tap on Play. */
  onPointerJump?: () => void;
  /** Also offer the timeline button beside the board while Undo is unavailable. */
  historyControl?: HTMLElement | null | undefined;
  /** A local game can show the board for Play without moving the controls on a single step. */
  onPointerPlay?: ((event: MouseEvent<HTMLButtonElement>) => void) | undefined;
  /** A finished sidebar replay must still yield keyboard shortcuts to dialogs. */
  shortcutScope?: 'sidebar' | 'review';
  /** The adjacent move list can pause even when selecting the already highlighted row. */
  pauseRef?: Ref<() => void>;
  /** The sandbox timeline and move list can both initiate a seek. */
  historyRegionRef?: RefObject<HTMLElement | null>;
}

type PlaybackSpeed = 0.5 | 1 | 2 | 5;
const PLAYBACK_SPEEDS: PlaybackSpeed[] = [0.5, 1, 2, 5];

// More closes before the browser delivers its toggle event and React removes the controls.
function isTimelineOpen(panel: HTMLElement | null): boolean {
  return panel !== null && !panel.closest('details:not([open])');
}

export function HistoryPlaybackPanel({
  totalMoves,
  currentMoveIndex,
  isViewingHistory,
  onMoveIndexChange: seek,
  onManualNavigation,
  onExitHistoryView: exitHistory,
  onPointerReturn,
  onEnterHistoryView,
  visible = true,
  hasSnapshots = true,
  reviewOnly = false,
  onPointerJump,
  historyControl,
  onPointerPlay = onPointerJump,
  shortcutScope = reviewOnly ? 'review' : 'sidebar',
  pauseRef,
  historyRegionRef,
}: HistoryPlaybackPanelProps) {
  const panelRef = useRef<HTMLDivElement>(null);
  const scrubber = useRef<HTMLInputElement>(null);
  const pointerJump = useRef(false);
  const restoreFocus = useRef<ReturnType<typeof captureFocusReturn>>(null);

  // The host can apply a seek later. Only move focus if the original control
  // disappears or becomes disabled when the requested position is shown.
  const onMoveIndexChange = useCallback(
    (index: number, source: 'manual' | 'timer' = 'manual') => {
      if (source === 'manual') onManualNavigation?.();
      restoreFocus.current =
        index === 0 || index === totalMoves ? captureFocusReturn(panelRef.current) : null;
      seek(index);
    },
    [onManualNavigation, seek, totalMoves]
  );
  const onExitHistoryView = useCallback(() => {
    restoreFocus.current = captureFocusReturn(panelRef.current);
    onManualNavigation?.();
    exitHistory();
  }, [onManualNavigation, exitHistory]);
  useLayoutEffect(() => {
    const restore = restoreFocus.current;
    restoreFocus.current = null;
    if (
      restore &&
      scrubber.current &&
      !scrubber.current.disabled &&
      isTimelineOpen(panelRef.current)
    ) {
      restore(scrubber.current);
    }
    if (pointerJump.current) {
      pointerJump.current = false;
      onPointerJump?.();
    }
  }, [currentMoveIndex, isViewingHistory, totalMoves, visible, hasSnapshots, onPointerJump]);

  // The sandbox checks the requested frame after render. Remember the focused
  // control before a failed seek disables the whole timeline and its move list.
  const unavailable = useRef<HTMLParagraphElement>(null);
  const returnOnFailure = useRef<ReturnType<typeof captureFocusReturn>>(null);
  useLayoutEffect(() => {
    const restore = returnOnFailure.current;
    returnOnFailure.current = null;
    if (!isTimelineOpen(panelRef.current)) return;
    if (unavailable.current) restore?.(unavailable.current);
    else if (isViewingHistory && hasSnapshots && historyRegionRef?.current) {
      returnOnFailure.current = captureFocusReturn(historyRegionRef.current);
    }
  }, [currentMoveIndex, isViewingHistory, hasSnapshots, historyRegionRef, visible, totalMoves]);

  const [isPlaying, setIsPlaying] = useState(false);
  const [playbackSpeed, setPlaybackSpeed] = useState<PlaybackSpeed>(1);
  useImperativeHandle(pauseRef, () => () => setIsPlaying(false), []);
  const showTimeline = visible && Number.isFinite(totalMoves) && totalMoves > 0;
  const canAdvance =
    showTimeline && hasSnapshots && isViewingHistory && currentMoveIndex < totalMoves;

  // A speed change can restart the timer while the parent is still loading
  // the next snapshot. Only a new position or a new Play should rearm it.
  const advanceRequested = useRef(false);
  useEffect(() => {
    advanceRequested.current = false;
  }, [currentMoveIndex, isPlaying]);

  // Parents may supply a fresh handler on every render. Use the latest
  // handler without restarting the delay until the displayed move changes.
  const advance = useEffectEvent((index: number) => {
    if (!isPlaying || !canAdvance) return;
    // A dialog can open between ticks, including just before the return to live play.
    if (
      !isTimelineOpen(panelRef.current) ||
      (shortcutScope === 'sidebar' ? isSidebarPlaybackBlocked() : !isInTopDialog(panelRef.current))
    ) {
      setIsPlaying(false);
      return;
    }
    if (advanceRequested.current) return;
    advanceRequested.current = true;
    onMoveIndexChange(index, 'timer');
  });
  useEffect(() => {
    if (!isPlaying) return;
    if (!canAdvance) {
      // Losing the timeline must not restart playback when it returns.
      setIsPlaying(false);
      return;
    }

    // Each displayed move gets one request, even if the parent takes
    // longer than a playback interval to show the next snapshot.
    return schedulePlaybackStep(
      1000 / playbackSpeed,
      () => advance(currentMoveIndex + 1),
      () => setIsPlaying(false)
    );
  }, [isPlaying, canAdvance, currentMoveIndex, playbackSpeed]);

  const handleStepBack = useCallback(
    (event?: MouseEvent) => {
      if (currentMoveIndex > 0) {
        pointerJump.current = !!event?.detail && currentMoveIndex === 1;
        if (!isViewingHistory) {
          onEnterHistoryView();
        }
        setIsPlaying(false);
        onMoveIndexChange(currentMoveIndex - 1);
      }
    },
    [currentMoveIndex, isViewingHistory, onEnterHistoryView, onMoveIndexChange]
  );

  const handleStepForward = useCallback(
    (event?: MouseEvent) => {
      if (currentMoveIndex < totalMoves) {
        pointerJump.current = !!event?.detail && currentMoveIndex === totalMoves - 1;
        if (!isViewingHistory) {
          onEnterHistoryView();
        }
        setIsPlaying(false);
        onMoveIndexChange(currentMoveIndex + 1);
      }
    },
    [currentMoveIndex, totalMoves, isViewingHistory, onEnterHistoryView, onMoveIndexChange]
  );

  const handlePlayPause = useCallback(() => {
    if (!reviewOnly && currentMoveIndex >= totalMoves && isViewingHistory) {
      return;
    }
    if (!isViewingHistory) {
      onEnterHistoryView();
      onMoveIndexChange(0);
    } else if (reviewOnly && currentMoveIndex >= totalMoves) {
      onMoveIndexChange(0);
    } else {
      onManualNavigation?.();
    }
    setIsPlaying((prev) => !prev);
  }, [
    reviewOnly,
    currentMoveIndex,
    totalMoves,
    isViewingHistory,
    onEnterHistoryView,
    onManualNavigation,
    onMoveIndexChange,
  ]);

  const playToggle = usePlaybackPress(
    showTimeline && hasSnapshots ? isPlaying : null,
    () => {
      if (isPlaying) handlePlayPause();
    },
    (event) => {
      // Only a deliberate Play should scroll back to the board.
      if (event.detail && !isPlaying) onPointerPlay?.(event);
      handlePlayPause();
    }
  );

  const atStart = currentMoveIndex === 0 && isViewingHistory;
  const handleJumpToStart = useCallback(
    (event?: MouseEvent) => {
      if (atStart) return;
      pointerJump.current = !!event?.detail;
      if (!isViewingHistory) {
        onEnterHistoryView();
      }
      onMoveIndexChange(0);
      setIsPlaying(false);
    },
    [atStart, isViewingHistory, onEnterHistoryView, onMoveIndexChange]
  );

  const handleJumpToEnd = useCallback(
    (event?: MouseEvent) => {
      pointerJump.current = !!event?.detail;
      // As with stepping and scrubbing, the host owns the transition back to live play.
      onMoveIndexChange(totalMoves);
      setIsPlaying(false);
    },
    [totalMoves, onMoveIndexChange]
  );

  const handleScrubberChange = useCallback(
    (e: ChangeEvent<HTMLInputElement>) => {
      const parsed = Number.parseInt(e.target.value, 10);
      if (!Number.isFinite(parsed)) {
        return;
      }
      const newIndex = Math.max(0, Math.min(totalMoves, parsed));
      if (!isViewingHistory) {
        onEnterHistoryView();
      }
      setIsPlaying(false);
      onMoveIndexChange(newIndex);
    },
    [totalMoves, isViewingHistory, onEnterHistoryView, onMoveIndexChange]
  );

  // Keyboard shortcuts
  useEffect(() => {
    if (!showTimeline || !hasSnapshots) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (!isTimelineOpen(panelRef.current)) return;
      // Board controls can open over a finished review. The timeline keeps its keys
      // when a click beside the buttons has moved the focus to the page.
      if (shortcutScope === 'review' && !isInTopDialog(panelRef.current)) return;
      if (!shouldHandlePlaybackKey(e, shortcutScope, scrubber.current)) return;

      switch (e.key) {
        case 'ArrowLeft':
          e.preventDefault();
          handleStepBack();
          break;
        case 'ArrowRight':
          e.preventDefault();
          handleStepForward();
          break;
        case ' ':
          e.preventDefault();
          handlePlayPause();
          break;
        case 'Home':
          e.preventDefault();
          handleJumpToStart();
          break;
        case 'End':
          // After the sandbox returns to live play, a held End must not exit again.
          if (!isViewingHistory) return;
          e.preventDefault();
          handleJumpToEnd();
          break;
        case 'Escape':
          if (isViewingHistory) {
            e.preventDefault();
            onExitHistoryView();
          }
          break;
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [
    showTimeline,
    shortcutScope,
    hasSnapshots,
    isViewingHistory,
    handleStepBack,
    handleStepForward,
    handlePlayPause,
    handleJumpToStart,
    handleJumpToEnd,
    onExitHistoryView,
  ]);

  if (!showTimeline) {
    return null;
  }

  const atEnd = currentMoveIndex >= totalMoves;
  const shownMove = isViewingHistory ? currentMoveIndex : totalMoves;

  const icon = (
    <svg className="h-5 w-5" fill="currentColor" viewBox="0 0 20 20" aria-hidden="true">
      <path d={isPlaying ? 'M4 3h4v14H4zM12 3h4v14h-4z' : 'M5 2.5v15L18 10z'} />
    </svg>
  );

  return (
    <div
      ref={panelRef}
      className="grid min-w-0 grid-cols-1 gap-3"
      onKeyDown={(event) => {
        // A held Enter can click Pause just after Play. Arrows still repeat.
        if (event.repeat && event.key === 'Enter' && event.target instanceof HTMLButtonElement) {
          event.preventDefault();
        }
      }}
    >
      {historyControl &&
        canAdvance &&
        createPortal(
          <button
            type="button"
            {...playToggle}
            className="grid size-[44px] place-items-center rounded-full bg-accent text-on-accent hover:bg-accent-hover"
            aria-label={isPlaying ? 'Pause history' : 'Play history'}
            title={isPlaying ? 'Pause history' : 'Play history'}
          >
            {icon}
          </button>,
          historyControl
        )}
      {shortcutScope === 'sidebar' && (
        <div className="flex min-h-9 flex-wrap items-center justify-between gap-2">
          <h2 className="text-xl">Look back</h2>
          {!reviewOnly && isViewingHistory && hasSnapshots && (
            <Button
              size="sm"
              variant="secondary"
              onClick={(event) => {
                if (event.detail && onPointerReturn) onPointerReturn(event);
                else onExitHistoryView();
              }}
            >
              Back to the game
            </Button>
          )}
        </div>
      )}

      <div className="flex items-center justify-center gap-1">
        <StepButton
          label="Jump to start"
          keyName="Home"
          onClick={handleJumpToStart}
          disabled={!hasSnapshots || atStart}
          path="M5 4v12M15 4l-7 6 7 6"
        />
        <StepButton
          label="Step back"
          keyName="←"
          onClick={handleStepBack}
          disabled={!hasSnapshots || atStart}
          path="m13 4-7 6 7 6"
        />
        <button
          type="button"
          {...playToggle}
          disabled={!hasSnapshots || (!reviewOnly && atEnd && isViewingHistory)}
          className="mx-1 grid h-12 w-12 place-items-center rounded-full bg-accent text-on-accent hover:bg-accent-hover disabled:cursor-not-allowed disabled:opacity-40"
          title={isPlaying ? 'Pause (Space)' : 'Play (Space)'}
          aria-label={isPlaying ? 'Pause' : 'Play'}
        >
          {icon}
        </button>
        <StepButton
          label="Step forward"
          keyName="→"
          onClick={handleStepForward}
          disabled={!hasSnapshots || atEnd}
          path="m7 4 7 6-7 6"
        />
        <StepButton
          label="Jump to end"
          keyName="End"
          onClick={handleJumpToEnd}
          disabled={!hasSnapshots || atEnd}
          path="M15 4v12M5 4l7 6-7 6"
        />
      </div>

      <div className="flex items-center gap-3">
        <input
          ref={scrubber}
          type="range"
          min={0}
          max={totalMoves}
          value={shownMove}
          onPointerDown={(event) => {
            // A drag can start just before the last tick, without a value change.
            if (event.button === 0) setIsPlaying(false);
          }}
          onKeyDown={(event) => {
            if (hasSnapshots && isPlaying && isScrubberSeek(event.nativeEvent)) setIsPlaying(false);
          }}
          onChange={hasSnapshots ? handleScrubberChange : undefined}
          className="h-6 min-w-0 flex-1 cursor-pointer accent-accent disabled:cursor-not-allowed"
          aria-label="Move scrubber"
          disabled={!hasSnapshots}
        />
        <span className="text-base text-soft tabular-nums">
          Move {shownMove} of {totalMoves}
        </span>
      </div>

      <fieldset className="flex min-w-0 flex-wrap items-center gap-1">
        <legend className="float-left mr-2 text-base text-soft">Speed</legend>
        {PLAYBACK_SPEEDS.map((speed) => (
          <button
            key={speed}
            type="button"
            disabled={!hasSnapshots}
            onClick={() => setPlaybackSpeed(speed)}
            aria-pressed={playbackSpeed === speed}
            className="min-h-9 min-w-9 rounded-lg px-2 text-base font-medium hover:bg-raised aria-pressed:bg-ink aria-pressed:text-ground"
          >
            {speed}x
          </button>
        ))}
      </fieldset>

      {!hasSnapshots && (
        <p ref={unavailable} role="status" tabIndex={-1} className="text-soft">
          Earlier board positions are unavailable. You can still read the move list.
        </p>
      )}
    </div>
  );
}

function StepButton({
  label,
  keyName,
  path,
  ...button
}: {
  label: string;
  keyName: string;
  path: string;
  onClick: (event: MouseEvent<HTMLButtonElement>) => void;
  disabled: boolean;
}) {
  return (
    <button
      type="button"
      {...button}
      className="grid h-11 w-11 place-items-center rounded-xl hover:bg-raised disabled:cursor-not-allowed disabled:opacity-40"
      title={`${label} (${keyName})`}
      aria-label={label}
    >
      <svg
        className="h-5 w-5"
        viewBox="0 0 20 20"
        fill="none"
        stroke="currentColor"
        strokeWidth="2.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        aria-hidden="true"
      >
        <path d={path} />
      </svg>
    </button>
  );
}

export default HistoryPlaybackPanel;
