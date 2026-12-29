/**
 * PlaybackControls - Transport controls for game replay.
 *
 * Provides step forward/backward, play/pause, speed selector, and scrubber.
 */

import React, { useCallback } from 'react';
import { isScrubberSeek, preventHeldEnter } from '../../utils/playbackShortcuts';
import type { PlaybackSpeed } from '../../types/replay';

export interface PlaybackControlsProps {
  scrubberRef?: React.Ref<HTMLInputElement>;
  currentMove: number;
  /** A service-backed seek can be redirected while its frame loads. */
  pendingMove?: number | null;
  totalMoves: number;
  isPlaying: boolean;
  playbackSpeed: PlaybackSpeed;
  isLoading?: boolean;
  canStepForward: boolean;
  /** The host can rewind on Play when the final position is displayed. */
  canRestart?: boolean;
  canStepBackward: boolean;
  onStepForward: () => void;
  onStepBackward: () => void;
  onJumpToStart: () => void;
  onJumpToEnd: () => void;
  onJumpToMove: (move: number) => void;
  onTogglePlay: () => void;
  onSetSpeed: (speed: PlaybackSpeed) => void;
  className?: string;
}

const SPEED_OPTIONS: PlaybackSpeed[] = [0.5, 1, 2, 4];

export function PlaybackControls({
  scrubberRef,
  currentMove,
  pendingMove = null,
  totalMoves,
  isPlaying,
  playbackSpeed,
  isLoading = false,
  canStepForward,
  canRestart = false,
  canStepBackward,
  onStepForward,
  onStepBackward,
  onJumpToStart,
  onJumpToEnd,
  onJumpToMove,
  onTogglePlay,
  onSetSpeed,
  className = '',
}: PlaybackControlsProps) {
  const safeTotal = Number.isFinite(totalMoves) && totalMoves > 0 ? Math.floor(totalMoves) : 0;
  const seeking = isLoading && pendingMove !== null;
  const position = seeking ? pendingMove : currentMove;
  const safeCurrent = Number.isFinite(position)
    ? Math.max(0, Math.min(safeTotal, Math.floor(position)))
    : 0;
  const positionLabel = `${seeking ? 'Loading move' : 'Move'} ${safeCurrent}`;
  const canPlay = !isLoading && (canStepForward || canRestart);
  const canSeek = (!isLoading || seeking) && safeTotal > 0;

  const handleScrubberChange = useCallback(
    (e: React.ChangeEvent<HTMLInputElement>) => {
      if (!canSeek) return;
      const value = e.currentTarget.valueAsNumber;
      if (!Number.isFinite(value)) return;
      // Keyboard and assistive technology can seek without a pointer press.
      if (isPlaying) onTogglePlay();
      onJumpToMove(Math.max(0, Math.min(safeTotal, Math.round(value))));
    },
    [canSeek, isPlaying, onTogglePlay, safeTotal, onJumpToMove]
  );

  const buttonClass =
    'px-3 py-2 min-h-[44px] rounded border border-slate-600 text-xs ' +
    'disabled:opacity-40 disabled:cursor-not-allowed ' +
    'hover:border-slate-400 hover:bg-slate-700/50 transition ' +
    'touch-manipulation';

  return (
    <div className={`space-y-2 ${className}`}>
      {/* Transport buttons */}
      <div className="flex items-center justify-center gap-1">
        <button
          type="button"
          onClick={onJumpToStart}
          disabled={!canStepBackward || isLoading}
          className={buttonClass}
          aria-label="Jump to start"
          title="Jump to start"
        >
          ⏮
        </button>
        <button
          type="button"
          onClick={onStepBackward}
          disabled={!canStepBackward || isLoading}
          className={buttonClass}
          aria-label="Step backward"
          title="Step backward (←)"
        >
          ◀
        </button>
        <button
          type="button"
          onKeyDown={preventHeldEnter}
          onClick={onTogglePlay}
          disabled={!isPlaying && !canPlay}
          className={`${buttonClass} px-3 ${isPlaying ? 'bg-emerald-900/40 border-emerald-500/50' : ''}`}
          aria-label={isPlaying ? 'Pause' : 'Play'}
          title={
            isPlaying ? 'Pause (Space)' : canRestart ? 'Play from start (Space)' : 'Play (Space)'
          }
        >
          {isPlaying ? '⏸' : '▶'}
        </button>
        <button
          type="button"
          onClick={onStepForward}
          disabled={!canStepForward || isLoading}
          className={buttonClass}
          aria-label="Step forward"
          title="Step forward (→)"
        >
          ▶
        </button>
        <button
          type="button"
          onClick={onJumpToEnd}
          disabled={!canStepForward || isLoading}
          className={buttonClass}
          aria-label="Jump to end"
          title="Jump to end"
        >
          ⏭
        </button>
      </div>

      {/* Speed selector */}
      <div className="flex items-center justify-center gap-2 text-[10px]">
        <span className="text-slate-400">Speed:</span>
        {SPEED_OPTIONS.map((speed) => (
          <button
            key={speed}
            type="button"
            onClick={() => onSetSpeed(speed)}
            className={`px-1.5 py-0.5 rounded border transition ${
              playbackSpeed === speed
                ? 'border-emerald-500/50 bg-emerald-900/40 text-emerald-200'
                : 'border-slate-600 text-slate-300 hover:border-slate-400'
            }`}
          >
            {speed}x
          </button>
        ))}
      </div>

      <div className="space-y-1">
        <input
          ref={scrubberRef}
          type="range"
          min={0}
          max={safeTotal}
          step={1}
          value={safeCurrent}
          disabled={!canSeek}
          onPointerDown={(event) => {
            // Hold the displayed move even before the thumb starts moving.
            if (event.button === 0 && canSeek && isPlaying) onTogglePlay();
          }}
          onKeyDown={(event) => {
            if (canSeek && isPlaying && isScrubberSeek(event.nativeEvent)) onTogglePlay();
          }}
          onChange={handleScrubberChange}
          className="block h-8 w-full cursor-pointer accent-emerald-500 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-emerald-400 disabled:cursor-not-allowed"
          aria-label="Playback position"
          aria-valuetext={`${positionLabel} of ${safeTotal}`}
        />

        {/* Move counter */}
        <div className="flex items-center justify-between text-[10px] text-slate-400">
          <span>{positionLabel}</span>
          <span>of {safeTotal}</span>
        </div>
      </div>
    </div>
  );
}
