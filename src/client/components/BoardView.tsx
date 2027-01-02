import { lineSegmentColors } from '../utils/lineRewardDisplay';
import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import {
  BOARD_CONFIGS,
  BoardType,
  BoardState,
  Position,
  isSquareBoard,
  positionToString,
  positionsEqual,
} from '../../shared/types/game';
import { formatPosition, type MoveNotationOptions } from '../../shared/engine/notation';
import { debugLog, isSandboxAnimationDebugEnabled } from '../../shared/utils/envFlags';
import type {
  BoardViewModel,
  CellViewModel,
  BoardDecisionHighlightsViewModel,
} from '../adapters/gameViewModels';
import { useAccessibility } from '../contexts/AccessibilityContext';
import { isInTopDialog } from './ui/Dialog';
import { useLook } from '../contexts/ThemeContext';
import { BoardSurface } from './board/BoardSurface';
import { ChainPath, LastMoveTrace, MovingStack } from './board/BoardPaths';
import { ClaimFill, LeavingRings, fillDelay } from './board/BoardEffects';
import { createBoardLayout, isHexBoardType, type PathStep } from './board/geometry';
import {
  MarkerArt,
  SelectedArt,
  SpaceNote,
  LeftBehind,
  StackArt,
  TargetArt,
  pieceColors,
} from './board/pieces';
import { DRAG_START_PX, useStackDrag, type StackDrag } from './board/useStackDrag';
import type { BoardClaim, BoardDeparture } from '../utils/boardPlayback';
import type { RingToLeave } from '../hooks/useRingToLeave';

// ═══════════════════════════════════════════════════════════════════════════
// Touch Gesture Support
// ═══════════════════════════════════════════════════════════════════════════

// Touch timing constants - per RR-CANON-R076, this is a Host/Adapter Layer UX concern
const LONG_PRESS_DELAY_MS = 500;
const DOUBLE_TAP_DELAY_MS = 300;

// Keyboard navigation helpers
interface FocusableCell {
  position: Position;
  key: string;
}

// Animation type for tracking piece animations
type AnimationType = 'place' | 'move' | 'capture' | 'chain_capture';

interface AnimationState {
  position: string; // positionToString key
  type: AnimationType;
}

/**
 * Animation data for a move, capture, or chain capture.
 * Used to animate pieces traveling from source to destination(s).
 */
export interface MoveAnimationData {
  /** Type of animation: 'move' for regular moves, 'capture' for captures, 'chain_capture' for chain captures */
  type: 'move' | 'capture' | 'chain_capture' | 'place';
  /** Source position (where the piece started) */
  from?: Position;
  /** Destination position (where the piece ended) */
  to: Position;
  /** The way it went, on a board with joined edges. */
  direction?: Position | undefined;
  /**
   * For chain captures: array of intermediate landing positions visited
   * during the chain, in order. The animation will visit each position sequentially.
   */
  intermediatePositions?: Position[];
  /** Player number who made the move (for piece color) */
  playerNumber: number;
  /** Stack height at the source (for rendering the moving piece) */
  stackHeight?: number;
  /** Cap height at the source */
  capHeight?: number;
  /** Unique ID for this animation (used for React keys and deduplication) */
  id: string;
  /** The rings that travel, from the top. Read from the board when left out. */
  rings?: readonly number[];
  /** A marker moves instead of a stack. */
  asMarker?: boolean;
  /** Time for each leg of the path, in milliseconds. */
  hopMs?: number;
  /** Already shown: only its trace is drawn. */
  settled?: boolean;
}

export interface BoardViewProps {
  boardType: BoardType;
  board: BoardState;
  /**
   * Optional precomputed board view model. When provided, this is used
   * for selection/valid-target state and cell-level presentation data,
   * while still allowing the component to fall back to the raw BoardState
   * for geometry and animation until the full view-model migration is
   * complete.
   */
  viewModel?: BoardViewModel;
  /** Currently selected position, or undefined if nothing is selected */
  selectedPosition?: Position | undefined;
  validTargets?: Position[];
  onCellClick?: ((position: Position) => void) | undefined;
  /** Identify the action under a finger only while a gesture is in progress. */
  touchKey?: ((pos: Position) => string | null) | undefined;
  /** Allow an online host to group native clicks by the browser's click count. */
  dispatchCellClick?:
    | ((pos: Position, detail: number, handle: ((to: Position) => void) | undefined) => void)
    | undefined;
  /** What the chosen stack will leave on its space, when it has a choice. */
  ringToLeave?: RingToLeave | undefined;
  isSpectator?: boolean;
  /**
   * Optional double-click handler, primarily used by the local sandbox
   * to distinguish between selection (single click) and stacked ring
   * placement (double click) during the ring placement phase.
   */
  onCellDoubleClick?: ((position: Position) => void) | undefined;
  /**
   * Optional context menu handler (right-click / long-press proxy),
   * used by the local sandbox to surface ring-count selection dialogs
   * for multi-ring placements.
   */
  onCellContextMenu?: ((position: Position) => void) | undefined;
  /**
   * Optional long-press handler for touch devices. Triggered after
   * LONG_PRESS_DELAY_MS (500ms) of continuous touch on a cell.
   * Used to show cell info tooltips on touch devices.
   * If not provided, falls back to onCellContextMenu.
   */
  onCellLongPress?: ((position: Position) => void) | undefined;
  /**
   * Optional movement grid overlay toggle. When true, an SVG overlay
   * renders faint movement lines and node dots based on a board-local
   * normalized geometry. This is shared between square and hex boards
   * and is intended for future use by the sandbox harness, history
   * visualizations, and AI/debug overlays.
   */
  showMovementGrid?: boolean;
  /**
   * When true, render algebraic coordinate labels (files/ranks) around
   * square boards. Currently leveraged by the sandbox to aid manual play.
   */
  showCoordinateLabels?: boolean;
  /**
   * When true, square board ranks are labeled from the bottom (chess-style):
   * bottom row = rank 1, top row = rank size. This matches the visual
   * convention where row y=0 (rendered at top) has the highest rank number.
   *
   * When false (default), ranks match the canonical notation system:
   * top row = rank 1, bottom row = rank size.
   *
   * This prop should be coordinated with the `squareRankFromBottom` option
   * in `MoveNotationOptions` so that MoveHistory coordinates align with
   * the board edge labels.
   */
  squareRankFromBottom?: boolean;
  /**
   * Optional rules-lab overlay: when true, highlight any detected lines
   * present in board.formedLines. Primarily used by the sandbox host and
   * scenario viewers for debugging line geometry.
   */
  showLineOverlays?: boolean;
  /**
   * Optional rules-lab overlay: when true, highlight territory/disconnected
   * regions derived from board.territories. Intended for sandbox/rules-lab
   * use rather than general gameplay.
   */
  showTerritoryRegionOverlays?: boolean;
  /**
   * Optional animation data for the last move. When provided, an animated
   * piece will travel from source to destination, visiting intermediate
   * positions for chain captures.
   */
  pendingAnimation?: MoveAnimationData | undefined;
  /** Past positions and recorded games share the board, but not the live move trace. */
  traceMode?: 'live' | 'replay' | 'history';
  /** A fork or a reloaded scenario can reuse the same game ID. */
  liveSession?: object | undefined;
  /**
   * Callback when an animation completes. Used to clear the animation state.
   */
  onAnimationComplete?: () => void;
  /** Spaces being claimed right now, still drawn unclaimed in `board`. */
  claim?: BoardClaim | undefined;
  /** Rings leaving for a player's total, already gone from `board`. */
  leaving?: BoardDeparture | undefined;
  /**
   * Optional callback to show keyboard shortcuts help overlay.
   * Triggered when user presses "?" key while focused on the board.
   */
  onShowKeyboardHelp?: () => void;
  /** Release any preview owned by the host when the board handles Escape. */
  onClearSelection?: (() => void) | undefined;
  /**
   * Optional chain capture path to visualize. When provided, renders
   * arrows connecting the positions in the capture sequence. Used during
   * chain_capture phase to show the path traversed so far.
   */
  chainCapturePath?: PathStep[];
  /**
   * Position key of a cell that should display the invalid-move shake animation.
   * Used to provide visual feedback when a player attempts an invalid move.
   * The animation is typically cleared automatically after ~400ms.
   */
  shakingCellKey?: string | null;
  /**
   * Optional decision-phase highlights as a direct prop, providing redundancy
   * with viewModel.decisionHighlights. When both are set, this prop takes
   * precedence to ensure highlights are always up-to-date even if the viewModel
   * is stale. Used for ring_elimination, territory_region_order, line_order,
   * and capture_direction decision contexts.
   * RR-FIX-2026-01-11: Added to fix visual feedback for elimination targets.
   */
  decisionHighlights?: BoardDecisionHighlightsViewModel;
  /**
   * Optional pending ring placement indicator for click-to-increment feature.
   * When provided, shows a badge with the pending count on the specified cell.
   */
  pendingRingPlacement?: { positionKey: string; count: number; playerNumber: number } | null;
  /**
   * Lets the player drag a stack to a landing space. Leave it out whenever pressing a
   * stack means something other than picking it, such as paying a cap.
   */
  stackDrag?: StackDrag | undefined;
}

// Keep the same uninterrupted files as formatPosition, including i on square19.
const generateFileLabels = (size: number): string[] =>
  Array.from({ length: size }, (_, x) => String.fromCharCode('a'.charCodeAt(0) + x));

/**
 * Generate rank labels for square boards.
 * @param size - The board size (8 or 19)
 * @param fromBottom - If true, labels are chess-style: bottom row = rank 1.
 *                     If false (default), labels match canonical notation: top row = rank 1.
 */
const generateRankLabels = (size: number, fromBottom = false): string[] =>
  fromBottom
    ? Array.from({ length: size }, (_, idx) => (size - idx).toString()) // [size..1] - chess style
    : Array.from({ length: size }, (_, idx) => (idx + 1).toString()); // [1..size] - canonical style

const TERRITORY_REGION_CLASSES = [
  'territory-region-a',
  'territory-region-b',
  'territory-region-c',
  'territory-region-d',
];

/** The board already shows its own error when it has no size to draw. */
const BoardError = () => (
  <div className="rounded-xl bg-red-950 p-8 text-center text-red-200">
    <p className="font-bold">The board could not be drawn</p>
    <p className="text-sm">Refresh the page to load the game again.</p>
  </div>
);

export const BoardView: React.FC<BoardViewProps> = ({
  boardType,
  board,
  viewModel,
  selectedPosition,
  validTargets = [],
  onCellClick,
  touchKey,
  dispatchCellClick = (pos, _detail, handle) => handle?.(pos),
  onCellDoubleClick,
  onCellContextMenu,
  onCellLongPress,
  showMovementGrid = false,
  showCoordinateLabels = false,
  isSpectator = false,
  showLineOverlays = false,
  showTerritoryRegionOverlays = false,
  pendingAnimation,
  traceMode = 'live',
  liveSession,
  onAnimationComplete,
  claim,
  leaving,
  onShowKeyboardHelp,
  onClearSelection,
  chainCapturePath,
  shakingCellKey,
  squareRankFromBottom = false,
  decisionHighlights: decisionHighlightsProp,
  pendingRingPlacement,
  stackDrag,
  ringToLeave,
}) => {
  const { colorVisionMode, effectiveReducedMotion } = useAccessibility();
  // Animation state tracking
  const [animations, setAnimations] = useState<AnimationState[]>([]);
  const prevBoardRef = useRef<BoardState | null>(null);

  // Keyboard navigation state
  const [focusedPosition, setFocusedPosition] = useState<Position | null>(null);
  const dragging = useStackDrag({
    liveSession,
    reviewing: traceMode !== 'live',
    drag: isSpectator ? undefined : stackDrag,
    selected: selectedPosition,
    onCellClick,
    onClearSelection,
  });
  const { boardRef: boardContainerRef, dropped, setDropped, cancelPress } = dragging;
  const draggedKey = dragging.dragged ? positionToString(dragging.dragged) : null;
  const cellRefs = useRef<Map<string, HTMLButtonElement>>(new Map());

  // Touch gesture state - persists across renders for double-tap detection
  // Per RR-CANON-R076, this is a Host/Adapter Layer UX concern
  const touchStateRef = useRef<{
    origin: { pos: Position; offer: string | null | undefined } | null;
    lastTapKey: string | null;
    lastTapTime: number;
    clickAfterTap: boolean;
    longPressTimer: ReturnType<typeof setTimeout> | null;
    activeKey: string | null;
    startX: number;
    startY: number;
    handledKey: string | null;
  }>({
    origin: null,
    lastTapKey: null,
    lastTapTime: 0,
    clickAfterTap: false,
    longPressTimer: null,
    activeKey: null,
    startX: 0,
    startY: 0,
    handledKey: null,
  });

  // The host can start sending a move during the hold. Use the committed
  // handler when the hold fires without restarting the timer on every render.
  const longPressAction = onCellLongPress ?? onCellContextMenu;
  const latestLongPress = useRef(longPressAction);
  React.useLayoutEffect(() => {
    latestLongPress.current = longPressAction;
  }, [longPressAction]);

  // The native menu and our timer can arrive in either order for the same touch.
  const fireLongPress = (pos: Position, key: string) => {
    const ts = touchStateRef.current;
    if (ts.activeKey !== key || ts.handledKey === key) return;
    if (ts.longPressTimer) clearTimeout(ts.longPressTimer);
    ts.longPressTimer = null;
    ts.lastTapKey = null;
    // On click-only boards a slow tap still needs its native click.
    // Keep tracking the finger until release in case the hold is cancelled.
    if (!latestLongPress.current) return;
    ts.handledKey = key;
    latestLongPress.current(pos);
  };

  const followsHandledTouch = (e: React.MouseEvent, key: string) => {
    const event = e.nativeEvent as MouseEvent & {
      pointerType?: string;
      sourceCapabilities?: { firesTouchEvents?: boolean };
    };
    if (event.pointerType !== 'touch' && !event.sourceCapabilities?.firesTouchEvents) return false;
    const ts = touchStateRef.current;
    // A layout shift can send the click to a different cell. Let the player retry.
    if (!ts.activeKey && ts.origin && positionToString(ts.origin.pos) !== key) {
      ts.lastTapKey = null;
      return true;
    }
    // An interrupted or handled press stays retired until the next touchstart.
    return ts.handledKey !== null || (e.type === 'dblclick' && ts.lastTapKey === key);
  };

  // Keep an interrupted cell until the next touch, even across focus and game changes.
  const cancelTouchGesture = useCallback(() => {
    const ts = touchStateRef.current;
    if (ts.longPressTimer) clearTimeout(ts.longPressTimer);
    ts.longPressTimer = null;
    // A browser can send the click after touchend has cleared activeKey.
    if (ts.origin) ts.handledKey = positionToString(ts.origin.pos);
    ts.activeKey = null;
    ts.origin = null;
    ts.lastTapKey = null;
    ts.clickAfterTap = false;
  }, []);

  // The double-tap interval only groups taps. A delayed native action still
  // belongs to the original offer until a fresh touch replaces it.
  React.useLayoutEffect(() => {
    const origin = touchStateRef.current.origin;
    if (origin && origin.offer !== touchKey?.(origin.pos)) cancelTouchGesture();
  }, [touchKey, cancelTouchGesture]);

  const handleTouchMove = (e: React.TouchEvent) => {
    const { startX, startY } = touchStateRef.current;
    const finger = e.touches[0];
    // Use the same tolerance as picking up a stack so a wobble can still tap.
    if (
      e.touches.length === 1 &&
      finger &&
      Math.hypot(finger.clientX - startX, finger.clientY - startY) < DRAG_START_PX
    )
      return;
    cancelTouchGesture();
  };

  // Escape or a mouse click can also withdraw a placement between taps.
  // Starting or redrawing the preview must still allow a real double tap.
  const previewKey = pendingRingPlacement?.positionKey;
  React.useLayoutEffect(() => {
    return previewKey ? cancelTouchGesture : undefined;
  }, [previewKey, cancelTouchGesture]);

  // A pinch can start on a space and add a finger in the margin. The cell
  // won't see that second touch until release, after a hold can already fire.
  useEffect(() => {
    if (isSpectator) return;
    const onInteraction = (event: TouchEvent | MouseEvent) => {
      // The count or Take it back can be activated by touch, mouse or keyboard.
      const onBoard =
        event.target instanceof Node && boardContainerRef.current?.contains(event.target);
      if (!onBoard || ('touches' in event && event.touches.length > 1)) cancelTouchGesture();
    };
    window.addEventListener('touchstart', onInteraction, { capture: true, passive: true });
    window.addEventListener('click', onInteraction, true);
    return () => {
      window.removeEventListener('touchstart', onInteraction, true);
      window.removeEventListener('click', onInteraction, true);
    };
  }, [isSpectator, cancelTouchGesture, boardContainerRef]);

  // Replay removes the live handlers without unmounting the board. Retire both
  // halves of a gesture on that boundary, but not on ordinary handler re-renders.
  const canTap = !!onCellClick;
  const canLongPress = !!longPressAction;
  const canDoubleTap = !!onCellDoubleClick;
  const listenForInterruptions = !isSpectator && (canTap || canLongPress || canDoubleTap);
  React.useLayoutEffect(() => {
    const interrupt = () => {
      cancelTouchGesture();
      cancelPress();
    };
    // A phone can hide the page without sending blur or touchcancel.
    const onVisibilityChange = () => {
      if (document.hidden) interrupt();
    };
    if (listenForInterruptions) {
      window.addEventListener('blur', interrupt);
      document.addEventListener('visibilitychange', onVisibilityChange);
    }
    return () => {
      window.removeEventListener('blur', interrupt);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      cancelTouchGesture();
    };
  }, [
    liveSession,
    isSpectator,
    canTap,
    canLongPress,
    listenForInterruptions,
    cancelTouchGesture,
    cancelPress,
  ]);

  // Placing the first ring turns off the two-ring shortcut. If its click
  // arrived while the next tap was down on that stack, let the ordinary
  // click edit the count. Never carry that tap onto a different landing.
  React.useLayoutEffect(() => {
    const ts = touchStateRef.current;
    if (
      canTap &&
      !canDoubleTap &&
      ts.clickAfterTap &&
      ts.activeKey &&
      ts.activeKey === ts.lastTapKey
    ) {
      ts.lastTapKey = null;
      ts.clickAfterTap = false;
      return;
    }
    cancelTouchGesture();
  }, [canTap, canDoubleTap, cancelTouchGesture]);

  // Keyboard feedback can temporarily replace the current selection's move count.
  const [keyAnnouncement, setKeyAnnouncement] = useState<string | null>(null);

  // Precompute a lookup map for view-model cells when provided
  const cellByKey = useMemo(() => {
    if (!viewModel) return null;
    const map = new Map<string, CellViewModel>();
    for (const cell of viewModel.cells) {
      map.set(cell.positionKey, cell);
    }
    return map;
  }, [viewModel]);

  // RR-FIX-2026-01-11: Use direct prop with fallback to viewModel.decisionHighlights.
  // This ensures highlights are always up-to-date even if the viewModel is stale.
  const effectiveDecisionHighlights = decisionHighlightsProp ?? viewModel?.decisionHighlights;

  // Precompute a lookup map for decision highlights when provided. When
  // multiple highlights target the same cell, primary intensity wins.
  const highlightByKey = useMemo(() => {
    type HighlightMeta = {
      intensity: 'primary' | 'secondary';
      groupIds?: string[];
      reviewLabel?: string | undefined;
      paymentLabel?: string | undefined;
    };

    const map = new Map<string, HighlightMeta>();
    if (effectiveDecisionHighlights) {
      for (const h of effectiveDecisionHighlights.highlights) {
        const existing = map.get(h.positionKey);
        if (!existing) {
          const next: HighlightMeta = {
            intensity: h.intensity,
            reviewLabel: h.reviewLabel,
            paymentLabel: h.paymentLabel,
          };
          if (h.groupId) {
            next.groupIds = [h.groupId];
          }
          map.set(h.positionKey, next);
          continue;
        }

        // Multiple offers at one position do not imply a unique payment.
        const preferred = existing.intensity === 'primary' ? existing : h;

        const nextGroupIds = existing.groupIds ? [...existing.groupIds] : [];
        if (h.groupId && !nextGroupIds.includes(h.groupId)) {
          nextGroupIds.push(h.groupId);
        }

        const next: HighlightMeta = {
          intensity: preferred.intensity,
          reviewLabel: preferred.reviewLabel,
        };
        if (nextGroupIds.length > 0) {
          next.groupIds = nextGroupIds;
        }

        map.set(h.positionKey, next);
      }
    }
    return map;
  }, [effectiveDecisionHighlights]);

  // Lightweight flags indicating the current decision highlight context. These
  // are used to tailor board-level animations (line bursts, pulsing targets,
  // etc.) without leaking PlayerChoice details into the view.
  const decisionChoiceKind = effectiveDecisionHighlights?.choiceKind;
  const segmentColors = useMemo(
    () => lineSegmentColors(effectiveDecisionHighlights),
    [effectiveDecisionHighlights]
  );
  const isLineDecisionContext =
    decisionChoiceKind === 'line_order' || decisionChoiceKind === 'line_reward';
  const isCaptureDirectionDecisionContext = decisionChoiceKind === 'capture_direction';
  const isRingEliminationDecisionContext = decisionChoiceKind === 'ring_elimination';
  const isTerritoryRegionDecisionContext = decisionChoiceKind === 'territory_region_order';

  const territoryRegionIdsInDisplayOrder =
    effectiveDecisionHighlights?.territoryRegions?.regionIdsInDisplayOrder ?? [];

  // Chain capture accessibility helpers: track which cells are part of the
  // currently visualized chain path so we can expose richer aria-labels.
  const chainCaptureKeySet = useMemo(() => {
    if (!chainCapturePath || chainCapturePath.length === 0) {
      return null;
    }
    const set = new Set<string>();
    for (const pos of chainCapturePath) {
      set.add(positionToString(pos));
    }
    return set;
  }, [chainCapturePath]);

  const chainCaptureCurrentKey =
    chainCapturePath && chainCapturePath.length > 0
      ? positionToString(chainCapturePath[chainCapturePath.length - 1])
      : null;

  // Rules-lab overlays: lightweight lookup maps for lines and territory
  // regions so we can cheaply decorate cells without re-walking geometry.
  const lineOverlayByKey = useMemo(() => {
    const map = new Map<string, number>();
    if (!showLineOverlays || !board.formedLines || board.formedLines.length === 0) {
      return map;
    }

    for (const line of board.formedLines) {
      for (const pos of line.positions) {
        const key = positionToString(pos);
        if (!map.has(key)) {
          map.set(key, line.player);
        }
      }
    }

    return map;
  }, [showLineOverlays, board]);

  const territoryOverlayByKey = useMemo(() => {
    const map = new Map<string, { player: number; isDisconnected: boolean }>();
    if (!showTerritoryRegionOverlays || !board.territories || board.territories.size === 0) {
      return map;
    }

    board.territories.forEach((territory) => {
      const { controllingPlayer, isDisconnected, spaces } = territory;
      for (const pos of spaces) {
        const key = positionToString(pos);
        if (!map.has(key)) {
          map.set(key, { player: controllingPlayer, isDisconnected });
        }
      }
    });

    return map;
  }, [showTerritoryRegionOverlays, board]);

  const effectiveBoardType: BoardType = viewModel?.boardType ?? boardType;
  const boardSize = isSquareBoard(effectiveBoardType)
    ? BOARD_CONFIGS[effectiveBoardType].size
    : isHexBoardType(effectiveBoardType)
      ? (viewModel?.size ?? board.size)
      : 0;
  const look = useLook();
  const layout = useMemo(
    () => createBoardLayout(effectiveBoardType, boardSize || 0, showCoordinateLabels),
    [effectiveBoardType, boardSize, showCoordinateLabels]
  );
  const edgeLabels = useMemo(
    () =>
      showCoordinateLabels && !layout.hex
        ? {
            files: generateFileLabels(boardSize),
            ranks: generateRankLabels(boardSize, squareRankFromBottom),
          }
        : undefined,
    [showCoordinateLabels, layout, boardSize, squareRankFromBottom]
  );
  const notationOptions = useMemo<MoveNotationOptions>(
    () => ({
      boardType: effectiveBoardType,
      squareRankFromBottom: squareRankFromBottom ?? false,
    }),
    [effectiveBoardType, squareRankFromBottom]
  );

  const allPositions: readonly FocusableCell[] = layout.spaces;

  // Find neighboring position in a given direction
  const findNeighbor = useCallback(
    (current: Position, dx: number, dy: number): Position | null => {
      const onBoard = (next: Position) => (layout.byKey.has(positionToString(next)) ? next : null);
      if (!layout.hex) return onBoard({ x: current.x + dx, y: current.y + dy });

      // On hex boards x is the row and y runs along it.
      const hexAt = (x: number, y: number) => onBoard({ x, y, z: -x - y });
      const x = current.x + dy;
      const y = current.y + dx;
      // Up goes up and to the left, down goes down and to the right. Where the edge is
      // in the way, take the other space in that row instead of stopping.
      return hexAt(x, y) ?? (dy !== 0 ? hexAt(x, y - dy) : null);
    },
    [layout]
  );

  // Move focus in a direction
  const moveFocus = useCallback(
    (dx: number, dy: number) => {
      if (!focusedPosition) {
        // If no focus, start at first position
        if (allPositions.length > 0) {
          const firstPos = allPositions[0].position;
          setFocusedPosition(firstPos);
          const key = positionToString(firstPos);
          const cellRef = cellRefs.current.get(key);
          if (cellRef) {
            cellRef.focus();
          }
        }
        return;
      }

      const neighbor = findNeighbor(focusedPosition, dx, dy);
      if (neighbor) {
        setFocusedPosition(neighbor);
        const key = positionToString(neighbor);
        const cellRef = cellRefs.current.get(key);
        if (cellRef) {
          cellRef.focus();
        }
      }
    },
    [focusedPosition, findNeighbor, allPositions]
  );

  // Handle keyboard navigation
  const handleKeyDown = useCallback(
    (e: React.KeyboardEvent<HTMLDivElement>) => {
      // Only handle navigation if we're in the board area
      if (!boardContainerRef.current?.contains(e.target as Node)) {
        return;
      }

      // Pressing a landing can submit pending rings before the host sees the key.
      if (e.defaultPrevented) return;
      const activatesCell = e.key === 'Enter' || e.key === ' ';
      if (
        (activatesCell || e.key === 'Escape') &&
        (e.nativeEvent.isComposing ||
          e.nativeEvent.keyCode === 229 ||
          e.ctrlKey ||
          e.metaKey ||
          e.altKey ||
          e.shiftKey ||
          !isInTopDialog(e.currentTarget))
      ) {
        // Suppress the button's native click, but leave Escape to the dialog.
        if (activatesCell) e.preventDefault();
        return;
      }

      switch (e.key) {
        case 'ArrowUp':
          e.preventDefault();
          moveFocus(0, -1);
          break;
        case 'ArrowDown':
          e.preventDefault();
          moveFocus(0, 1);
          break;
        case 'ArrowLeft':
          e.preventDefault();
          moveFocus(-1, 0);
          break;
        case 'ArrowRight':
          e.preventDefault();
          moveFocus(1, 0);
          break;
        case 'Enter':
        case ' ':
          e.preventDefault();
          // A second press can commit a move. Holding the key only selects once.
          if (e.repeat) return;
          if (focusedPosition && onCellClick && !isSpectator) {
            // The board region is a separate tab stop. Only activate the focused cell.
            const cell = cellRefs.current.get(positionToString(focusedPosition));
            if (cell !== e.currentTarget.ownerDocument.activeElement) return;
            onCellClick(focusedPosition);
            const stack = board.stacks.get(positionToString(focusedPosition));
            if (decisionChoiceKind === 'line_reward') {
              // The focused menu announces itself. No empty cell was selected.
              setKeyAnnouncement('');
            } else if (stack) {
              setKeyAnnouncement(
                `Selected stack at position. Height ${stack.stackHeight}, controlled by player ${stack.controllingPlayer}`
              );
            } else {
              setKeyAnnouncement('Selected empty cell');
            }
          }
          break;
        case 'Escape':
          // A review has no selection to cancel. Leave Escape to its dialog.
          if (!onClearSelection || isSpectator) return;
          e.preventDefault();
          if (e.repeat) return;
          // A local stack pick has no placement preview to retire its first tap.
          // A tap after Escape must select it again before it can add a ring.
          cancelTouchGesture();
          onClearSelection();
          setKeyAnnouncement('Selection cleared');
          break;
        case 'Home': {
          e.preventDefault();
          if (allPositions.length > 0) {
            const firstPos = allPositions[0].position;
            setFocusedPosition(firstPos);
            const key = positionToString(firstPos);
            const cellRef = cellRefs.current.get(key);
            cellRef?.focus();
          }
          break;
        }
        case 'End': {
          e.preventDefault();
          if (allPositions.length > 0) {
            const lastPos = allPositions[allPositions.length - 1].position;
            setFocusedPosition(lastPos);
            const key = positionToString(lastPos);
            const cellRef = cellRefs.current.get(key);
            cellRef?.focus();
          }
          break;
        }
        case '?':
          // Shift can produce '?' on the keyboard. Match the global help shortcut.
          if (
            !onShowKeyboardHelp ||
            e.nativeEvent.isComposing ||
            e.ctrlKey ||
            e.metaKey ||
            e.altKey
          ) {
            return;
          }
          e.preventDefault();
          if (!e.repeat) onShowKeyboardHelp();
          break;
        default:
          break;
      }
    },
    [
      focusedPosition,
      onCellClick,
      isSpectator,
      decisionChoiceKind,
      board.stacks,
      moveFocus,
      cancelTouchGesture,
      onClearSelection,
      allPositions,
      onShowKeyboardHelp,
    ]
  );

  // Undo and pointer input can clear a selection without pressing Escape.
  const selectionAnnouncement =
    selectedPosition && validTargets.length > 0
      ? `Piece selected. ${validTargets.length} valid move${validTargets.length === 1 ? '' : 's'} available`
      : '';
  useEffect(() => {
    if (selectionAnnouncement) setKeyAnnouncement(null);
  }, [selectedPosition, selectionAnnouncement]);

  // Register cell ref for keyboard navigation
  const registerCellRef = useCallback((key: string, ref: HTMLButtonElement | null) => {
    if (ref) {
      cellRefs.current.set(key, ref);
    } else {
      cellRefs.current.delete(key);
    }
  }, []);

  // Helper to get animation class for a position
  const getAnimationClass = useCallback(
    (posKey: string): string | undefined => {
      const anim = animations.find((a) => a.position === posKey);
      if (!anim) return undefined;

      switch (anim.type) {
        case 'place':
          return 'animate-piece-appear';
        case 'capture':
          return 'animate-capture-bounce';
        default:
          return undefined;
      }
    },
    [animations]
  );

  // Read the cue on board changes only. The host clearing it after
  // arrival should neither cancel a placement nor start another one.
  const boardCue = useRef(pendingAnimation);
  React.useLayoutEffect(() => {
    boardCue.current = pendingAnimation;
  }, [pendingAnimation]);
  const animationTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  useEffect(
    () => () => {
      clearTimeout(animationTimer.current);
      animationTimer.current = undefined;
    },
    []
  );
  useEffect(() => {
    // A seek can undo a payment or skip dozens of moves. Compare only
    // consecutive live boards, including when returning from a review.
    const prevBoard = traceMode === 'live' ? prevBoardRef.current : null;
    prevBoardRef.current = traceMode === 'live' ? board : null;
    if (
      prevBoard &&
      board.type === prevBoard.type &&
      board.stacks.size === prevBoard.stacks.size &&
      Array.from(board.stacks).every(([key, stack]) => {
        const previous = prevBoard.stacks.get(key);
        return (
          previous?.stackHeight === stack.stackHeight &&
          previous.controllingPlayer === stack.controllingPlayer
        );
      })
    )
      return;
    const active = animationTimer.current !== undefined;
    clearTimeout(animationTimer.current);
    animationTimer.current = undefined;
    const newAnimations: AnimationState[] = [];

    const cue = boardCue.current;
    if (prevBoard) {
      const slidTo = cue?.settled && cue.from ? positionToString(cue.to) : undefined;
      const moved = Array.from(prevBoard.stacks.keys()).some((key) => !board.stacks.has(key));
      board.stacks.forEach((stack, posKey) => {
        if (posKey === slidTo) return;
        const before = prevBoard.stacks.get(posKey);
        if (!before) {
          newAnimations.push({ position: posKey, type: moved ? 'move' : 'place' });
        } else if (stack.stackHeight > before.stackHeight) {
          newAnimations.push({ position: posKey, type: 'capture' });
        }
      });
    } else if (traceMode === 'replay' && cue?.type === 'place' && !cue.settled) {
      const position = positionToString(cue.to);
      if (board.stacks.get(position)?.controllingPlayer === cue.playerNumber) {
        newAnimations.push({ position, type: 'place' });
      }
    }

    if (newAnimations.length > 0) {
      debugLog(
        isSandboxAnimationDebugEnabled(),
        '[SandboxAnimationDebug] BoardView: board-diff animations',
        {
          boardType: board.type,
          positions: newAnimations.map((a) => ({ key: a.position, type: a.type })),
        }
      );

      setAnimations(newAnimations);

      // Clear animations after they complete (use the longest duration: 400ms for capture)
      animationTimer.current = setTimeout(() => {
        animationTimer.current = undefined;
        setAnimations([]);
      }, 450);
    } else if (active) {
      setAnimations([]);
    }
  }, [board, traceMode]);

  // The travelling stack is drawn once. The settled one stays hidden until it arrives.
  const [arrivedAnimationId, setArrivedAnimationId] = useState<string | null>(null);
  const travelPath = useMemo(
    (): PathStep[] =>
      pendingAnimation?.from
        ? [
            pendingAnimation.from,
            ...(pendingAnimation.intermediatePositions ?? []),
            { ...pendingAnimation.to, by: pendingAnimation.direction },
          ]
        : pendingAnimation
          ? [pendingAnimation.to]
          : [],
    [pendingAnimation]
  );
  // A new game or replay can show the same move before the old drop clears.
  const carriedByHand =
    traceMode === 'live' &&
    !!dropped &&
    dropped.liveSession === liveSession &&
    !!pendingAnimation?.from &&
    !pendingAnimation.asMarker &&
    dropped.player === pendingAnimation.playerNumber &&
    positionsEqual(dropped.from, pendingAnimation.from) &&
    positionsEqual(dropped.to, pendingAnimation.to);
  const travelling =
    pendingAnimation !== undefined &&
    !pendingAnimation.settled &&
    !carriedByHand &&
    travelPath.length > 1 &&
    !effectiveReducedMotion &&
    arrivedAnimationId !== pendingAnimation.id;
  const travellingKey = travelling ? positionToString(pendingAnimation.to) : undefined;

  const pendingAnimationId = pendingAnimation?.id;
  // A frame and the late timer can both report arrival before React
  // commits it. The settled trace can also survive a parent refresh.
  const reportedArrival = useRef<string | null>(null);
  const finishAnimation = useCallback(() => {
    if (pendingAnimationId === undefined || reportedArrival.current === pendingAnimationId) return;
    reportedArrival.current = pendingAnimationId;
    setArrivedAnimationId(pendingAnimationId);
    setDropped(null);
    onAnimationComplete?.();
  }, [pendingAnimationId, onAnimationComplete, setDropped]);
  useEffect(() => {
    if (pendingAnimationId !== undefined && !travelling) finishAnimation();
  }, [pendingAnimationId, travelling, finishAnimation]);

  // The host clears the animation on arrival. Keep each trace with its game,
  // including the live trace while someone looks back through the moves.
  const [liveTrace, setLiveTrace] = useState<{
    owner: object | undefined;
    path: readonly PathStep[];
  }>();
  const livePath = liveTrace && liveTrace.owner === liveSession ? liveTrace.path : [];
  useEffect(() => {
    if (traceMode === 'live' && travelPath.length > 0) {
      setLiveTrace({ owner: liveSession, path: travelPath });
    } else {
      setLiveTrace((trace) => (trace?.owner === liveSession ? trace : undefined));
    }
  }, [traceMode, travelPath, liveSession]);

  const [reviewTrace, setReviewTrace] = useState<{
    id: string;
    path: readonly PathStep[];
    frame?: BoardState;
  }>();
  useEffect(() => {
    if (traceMode !== 'replay') {
      setReviewTrace(undefined);
      return;
    }
    if (pendingAnimationId !== undefined) {
      setReviewTrace({ id: pendingAnimationId, path: travelPath });
      return;
    }
    // Keep the completed path on the frame shown when the host clears it.
    // A pass carries its own settled path. Rewinding to the initial frame
    // carries none, even if the destination is already occupied there.
    setReviewTrace((trace) => {
      if (!trace || trace.id !== arrivedAnimationId) return undefined;
      if (!trace.frame) return { ...trace, frame: board };
      return trace.frame === board ? trace : undefined;
    });
  }, [traceMode, travelPath, pendingAnimationId, arrivedAnimationId, board]);
  // Keep the arrow visible on the arrival render itself, before the effect
  // associates it with this frame. An interrupted slide never arrived.
  const arrivedPath =
    reviewTrace &&
    reviewTrace.id === arrivedAnimationId &&
    (!reviewTrace.frame || reviewTrace.frame === board)
      ? reviewTrace.path
      : [];
  const reviewPath = pendingAnimation ? travelPath : arrivedPath;
  const lastMovePath = traceMode === 'live' ? livePath : traceMode === 'replay' ? reviewPath : [];
  const lastMoveEnd = lastMovePath[lastMovePath.length - 1];
  const showLastMove =
    lastMoveEnd !== undefined &&
    !selectedPosition &&
    !chainCapturePath?.length &&
    board.stacks.has(positionToString(lastMoveEnd));

  const validTargetKeys = useMemo(
    () => new Set(validTargets.map(positionToString)),
    [validTargets]
  );
  // A picked stack that cannot move leaves the places for a new ring marked.
  const landingKeys = stackDrag ? new Set(stackDrag.targets.map(positionToString)) : null;
  const animatedKeys = new Set(
    animations.filter((anim) => anim.type !== 'place').map((anim) => anim.position)
  );

  /** Tap, double tap and long press share one record, so a drag cancels them all. */
  const touchHandlers = (pos: Position, key: string) => ({
    onTouchStart: (e: React.TouchEvent) => {
      if (isSpectator || e.touches.length !== 1) {
        cancelTouchGesture();
        return;
      }
      const ts = touchStateRef.current;
      if (ts.longPressTimer) clearTimeout(ts.longPressTimer);
      ts.activeKey = key;
      ts.origin = { pos, offer: touchKey?.(pos) };
      ts.startX = e.touches[0].clientX;
      ts.startY = e.touches[0].clientY;
      ts.handledKey = null;
      ts.longPressTimer = setTimeout(() => fireLongPress(pos, key), LONG_PRESS_DELAY_MS);
    },
    onTouchEnd: (e: React.TouchEvent) => {
      if (isSpectator || e.touches.length !== 0) return cancelTouchGesture();
      const ts = touchStateRef.current;
      const wasActive = ts.activeKey === key;
      const wasTap = ts.longPressTimer !== null;
      if (ts.longPressTimer) {
        clearTimeout(ts.longPressTimer);
        ts.longPressTimer = null;
      }
      if (!wasActive) return;
      ts.activeKey = null;
      // The hold may have opened a dialog under the finger. Letting go must not press it.
      if (ts.handledKey === key) e.preventDefault();
      if (!wasTap || !onCellDoubleClick) return;
      const now = Date.now();
      if (ts.lastTapKey === key && now - ts.lastTapTime < DOUBLE_TAP_DELAY_MS) {
        e.preventDefault();
        // A browser can still deliver a touch click after touchend.
        ts.handledKey = key;
        ts.lastTapKey = null;
        ts.lastTapTime = 0;
        // Only continue the same gesture when the first tap also fired a click.
        dispatchCellClick(pos, ts.clickAfterTap ? 2 : 0, onCellDoubleClick);
      } else {
        ts.lastTapKey = key;
        ts.lastTapTime = now;
        ts.clickAfterTap = false;
      }
    },
    onTouchMove: handleTouchMove,
    onTouchCancel: cancelTouchGesture,
  });

  const owners = new Map<string, number>(board.collapsedSpaces);
  cellByKey?.forEach((cell, key) => {
    if (cell.collapsedSpace) owners.set(key, cell.collapsedSpace.ownerPlayerNumber);
  });

  // Choices about which cap to pay or which area to claim take the whole board:
  // ordinary targets step back until they are settled.
  const boardIsAsking = isRingEliminationDecisionContext || isTerritoryRegionDecisionContext;

  const claimDelays =
    claim && new Map(claim.cells.map((cell, i) => [positionToString(cell), fillDelay(claim, i)]));

  const renderSpace = ({ position: pos, key, x, y }: (typeof layout.spaces)[number]) => {
    const roomAbove = y - layout.view.y;
    const cellVM = cellByKey?.get(key);
    const stack = cellVM?.stack ?? board.stacks.get(key);
    const rings = cellVM?.stack
      ? cellVM.stack.rings.map((ring) => ring.playerNumber)
      : board.stacks.get(key)?.rings;
    // A stack and a marker never share a space. If a snapshot says so, show the stack.
    const boardMarker = board.markers.get(key);
    const marker =
      cellVM?.marker?.playerNumber ??
      (!stack && boardMarker?.type === 'regular' ? boardMarker.player : undefined);
    const owner = owners.get(key);

    const isSelected =
      cellVM?.isSelected ?? !!(selectedPosition && positionsEqual(selectedPosition, pos));
    const isValid = cellVM?.isValidTarget ?? validTargetKeys.has(key);
    const showTarget = isValid && !boardIsAsking;
    const isLanding = showTarget && !!selectedPosition && (landingKeys?.has(key) ?? true);

    const highlight = highlightByKey.get(key);
    const intensity = highlight?.intensity;
    const groupIds = highlight?.groupIds ?? [];
    const isCaptureLanding = intensity === 'primary' && isCaptureDirectionDecisionContext;
    const isCaptureTarget = intensity === 'secondary' && isCaptureDirectionDecisionContext;
    const isEliminationTarget = intensity === 'primary' && isRingEliminationDecisionContext;
    const isTerritoryOption = intensity === 'primary' && isTerritoryRegionDecisionContext;
    const regionIndex =
      isTerritoryOption && groupIds.length === 1
        ? Math.max(0, territoryRegionIdsInDisplayOrder.indexOf(groupIds[0]))
        : -1;

    const hasArrived = !!stack && animatedKeys.has(key);
    if (hasArrived) {
      debugLog(
        isSandboxAnimationDebugEnabled(),
        '[SandboxAnimationDebug] BoardView: destination pulse',
        { key, boardType }
      );
    }

    const lineOverlayPlayer = lineOverlayByKey.get(key);
    const territoryOverlay = territoryOverlayByKey.get(key);
    const pendingRings =
      pendingRingPlacement?.positionKey === key && !cellVM?.stack ? pendingRingPlacement : null;
    const canDrag =
      !isSpectator &&
      !!stackDrag &&
      (stack?.controllingPlayer === stackDrag.player || (!!pendingRings && isSelected));
    const isFocused = !!focusedPosition && positionsEqual(focusedPosition, pos);
    const leaving = ringToLeave && positionsEqual(ringToLeave.position, pos) ? ringToLeave : null;

    const contents = stack
      ? `Stack height ${stack.stackHeight}, cap ${stack.capHeight}, player ${stack.controllingPlayer}`
      : marker !== undefined
        ? `Marker of player ${marker}`
        : owner !== undefined
          ? `Territory of player ${owner}`
          : 'Empty cell';
    const notes: string[] = [];
    if (highlight?.reviewLabel) notes.push(highlight.reviewLabel);
    // A shared marker opens the choices. A unique one can submit a move.
    if (
      decisionChoiceKind === 'line_reward' &&
      marker !== undefined &&
      groupIds.length > 1 &&
      canTap &&
      !isSpectator
    ) {
      notes.push('Show line choices');
    }
    if (isCaptureLanding) notes.push('Capture landing, valid move target');
    else if (isCaptureTarget) notes.push('Capture target stack');
    if (isEliminationTarget) notes.push(highlight?.paymentLabel ?? 'Ring elimination candidate');
    if (isTerritoryOption) {
      notes.push(
        groupIds.length > 1
          ? 'Overlapping territory regions for this choice'
          : regionIndex >= 0
            ? `Territory region option ${regionIndex + 1}`
            : 'Territory region option'
      );
    }
    if (chainCaptureKeySet?.has(key)) {
      notes.push(
        chainCaptureCurrentKey === key
          ? 'Current capture position in chain'
          : 'Visited position in capture chain'
      );
    }
    if (isValid && notes.length === 0) notes.push('Valid move target');
    if (leaving) notes.push(`Leaves ${leaving.leaves ? `its ${leaving.leaves} ring` : 'a marker'}`);
    const label = [`Cell ${formatPosition(pos, notationOptions)}`, contents, ...notes].join('. ');

    const className = [
      'board-space',
      layout.hex ? 'rounded-full' : 'rounded-[8%]',
      isSpectator ? 'cursor-default' : canDrag ? 'cursor-grab' : 'cursor-pointer',
      intensity === 'primary' && !isRingEliminationDecisionContext
        ? 'decision-highlight-primary'
        : '',
      intensity === 'primary' && isLineDecisionContext ? 'line-formation-burst' : '',
      intensity === 'secondary' ? 'decision-highlight-secondary' : '',
      hasArrived && !boardIsAsking ? 'move-destination-pulse' : '',
      isCaptureLanding ? 'decision-pulse-capture' : '',
      isCaptureTarget ? 'capture-target-pulse' : '',
      isEliminationTarget ? 'decision-pulse-elimination' : '',
      isTerritoryOption ? 'decision-pulse-territory' : '',
      isTerritoryOption && groupIds.length > 1 ? 'territory-region-overlap' : '',
      regionIndex >= 0 ? TERRITORY_REGION_CLASSES[Math.min(regionIndex, 3)] : '',
      ...groupIds.map((id) => segmentColors.get(id)),
      isSelected ? 'selected-cell' : '',
      showTarget ? 'valid-move-cell' : '',
      isLanding && !intensity ? 'landing-space' : '',
      shakingCellKey === key ? 'invalid-move-shake' : '',
    ]
      .filter(Boolean)
      .join(' ');

    const spaceName =
      showCoordinateLabels && layout.hex && !stack && marker === undefined && !showTarget
        ? formatPosition(pos, notationOptions)
        : null;
    const hasArt =
      stack || marker !== undefined || isSelected || showTarget || pendingRings || spaceName;

    return (
      <button
        key={key}
        ref={(ref) => registerCellRef(key, ref)}
        type="button"
        data-x={pos.x}
        data-y={pos.y}
        data-z={layout.hex ? pos.z : undefined}
        data-owner={owner}
        data-stack-pickup={
          canDrag && !selectedPosition && !isSelected && !intensity && !showTarget
            ? 'true'
            : undefined
        }
        data-board-choice={
          isEliminationTarget || isTerritoryOption || isCaptureLanding
            ? decisionChoiceKind
            : undefined
        }
        data-decision-highlight={intensity}
        data-line-overlay={lineOverlayPlayer !== undefined ? 'true' : undefined}
        data-line-overlay-player={lineOverlayPlayer}
        data-region-overlay={territoryOverlay ? 'true' : undefined}
        data-region-overlay-player={territoryOverlay?.player}
        data-region-overlay-disconnected={territoryOverlay?.isDisconnected ? 'true' : undefined}
        onClick={(e) => {
          if (isSpectator) return;
          const ts = touchStateRef.current;
          if (followsHandledTouch(e, key)) return;
          ts.clickAfterTap = ts.lastTapKey === key;
          dispatchCellClick(pos, e.detail, onCellClick);
        }}
        onDoubleClick={(e) =>
          !isSpectator &&
          !followsHandledTouch(e, key) &&
          dispatchCellClick(pos, e.detail, onCellDoubleClick)
        }
        onContextMenu={(e) => {
          e.preventDefault();
          if (isSpectator || followsHandledTouch(e, key)) return;
          if (touchStateRef.current.activeKey === key) fireLongPress(pos, key);
          else onCellContextMenu?.(pos);
        }}
        onFocus={() => setFocusedPosition(pos)}
        {...touchHandlers(pos, key)}
        onPointerDown={canDrag ? (e) => dragging.start(e, pos) : undefined}
        className={className}
        style={{
          left: `${((x - 50 - layout.view.x) / layout.view.width) * 100}%`,
          top: `${((y - 50 - layout.view.y) / layout.view.height) * 100}%`,
          width: `${(100 / layout.view.width) * 100}%`,
          height: `${(100 / layout.view.height) * 100}%`,
          // The picked stack follows a finger; anywhere else the page scrolls.
          touchAction: canDrag && isSelected ? 'none' : undefined,
        }}
        disabled={isSpectator}
        tabIndex={isFocused ? 0 : -1}
        aria-label={label}
        aria-pressed={isSelected || undefined}
      >
        {hasArt && (
          <svg viewBox="-50 -50 100 100" className="board-space-art" aria-hidden="true">
            {isSelected && <SelectedArt onStack={!!stack} />}
            {showTarget && (
              <TargetArt
                kind={
                  stack ? 'stack' : marker !== undefined ? 'marker' : isLanding ? 'free' : 'open'
                }
              />
            )}
            {spaceName && (
              <text
                y={8}
                textAnchor="middle"
                fontFamily="var(--font-display)"
                fontWeight={600}
                fontSize={25}
                fill={
                  owner && look === 'approachable'
                    ? pieceColors(owner, colorVisionMode).on
                    : owner && colorVisionMode === 'normal'
                      ? `var(--color-on-ground-${owner}, var(--color-on-space, var(--color-on-wood)))`
                      : 'var(--color-on-space, var(--color-on-wood))'
                }
                data-coordinate="space"
              >
                {spaceName}
              </text>
            )}
            {marker !== undefined && (
              <g
                data-piece="marker"
                data-player={marker}
                opacity={travellingKey === key && pendingAnimation?.asMarker ? 0 : undefined}
                {...(claimDelays?.has(key) && {
                  className: 'claimed-marker',
                  style: { animationDelay: `${claimDelays.get(key)}ms` },
                })}
              >
                <MarkerArt player={marker} mode={colorVisionMode} />
              </g>
            )}
            {showTarget && marker !== undefined && <SpaceNote text="−1" />}
            {stack && rings && (
              <g
                data-piece="stack"
                data-height={stack.stackHeight}
                data-cap={stack.capHeight}
                data-player={stack.controllingPlayer}
                className={`${getAnimationClass(key) ?? ''} ${
                  isEliminationTarget ? 'decision-elimination-stack-pulse' : ''
                }`.trim()}
                opacity={
                  travellingKey === key && !pendingAnimation?.asMarker
                    ? 0
                    : draggedKey === key
                      ? 0.3
                      : undefined
                }
              >
                <StackArt
                  rings={leaving?.goes.rings ?? rings}
                  mode={colorVisionMode}
                  roomAbove={roomAbove}
                />
              </g>
            )}
            {leaving && (
              <g data-piece="leaving" data-leaves={leaving.leaves ?? 'marker'}>
                <LeftBehind
                  {...leaving}
                  player={leaving.goes.controllingPlayer}
                  mode={colorVisionMode}
                />
              </g>
            )}
            {pendingRings && (
              <g className="animate-pulse" data-piece="pending" data-height={pendingRings.count}>
                <StackArt
                  rings={Array<number>(pendingRings.count).fill(pendingRings.playerNumber)}
                  mode={colorVisionMode}
                  roomAbove={roomAbove}
                />
              </g>
            )}
          </svg>
        )}
      </button>
    );
  };

  const keyboardHelp = [
    'Use arrow keys to navigate',
    !isSpectator && onCellClick && 'Enter or Space to select',
    !isSpectator && onClearSelection && 'Escape to clear selection',
    'Home or End to jump',
    onShowKeyboardHelp && 'question mark for board controls and shortcuts',
  ]
    .filter(Boolean)
    .join(', ');
  const boardAriaName =
    effectiveBoardType === 'hex8'
      ? 'Hex 8'
      : effectiveBoardType === 'hexagonal'
        ? 'Hexagonal'
        : `${boardSize}x${boardSize}`;

  if (!boardSize || boardSize < 1) {
    console.error('[BoardView] The board has no size to draw:', {
      size: board.size,
      boardType: board.type,
    });
  }

  const joined = board.edges === 'joined';
  const ratio = layout.view.width / layout.view.height;
  const carriedRings = pendingAnimation
    ? (pendingAnimation.rings ??
      board.stacks.get(positionToString(pendingAnimation.to))?.rings ??
      Array<number>(Math.max(1, pendingAnimation.stackHeight ?? 1)).fill(
        pendingAnimation.playerNumber
      ))
    : [];

  const draggedRings =
    draggedKey === null
      ? null
      : (board.stacks.get(draggedKey)?.rings ??
        (pendingRingPlacement?.positionKey === draggedKey
          ? Array<number>(pendingRingPlacement.count).fill(pendingRingPlacement.playerNumber)
          : null));

  return (
    // The board is as wide as its column, unless that would make it taller than
    // the room its host leaves for it (--board-max-height).
    <div
      ref={boardContainerRef}
      className="board-container board-scaling-wrapper"
      style={{
        aspectRatio: `${layout.view.width} / ${layout.view.height}`,
        maxWidth: `calc(var(--board-max-height, 92dvh) * ${ratio.toFixed(4)})`,
      }}
      data-testid="board-view"
      tabIndex={0}
      onKeyDown={handleKeyDown}
      role="region"
      aria-label={`${boardAriaName} game board.${joined ? ' Its edges are joined: left to right and top to bottom.' : ''} ${keyboardHelp}`}
    >
      {!boardSize || boardSize < 1 ? (
        <BoardError />
      ) : (
        <div
          role="grid"
          aria-label={layout.hex ? 'Hexagonal game board' : `${boardAriaName} game board`}
          className={`absolute inset-0 ${draggedKey ? 'dragging-stack' : ''}`}
          {...dragging.gridEvents}
        >
          <BoardSurface
            layout={layout}
            owners={owners}
            mode={colorVisionMode}
            showLines={showMovementGrid}
            edgeLabels={edgeLabels}
            joined={joined}
          />
          {claim && (
            <ClaimFill key={claim.id} layout={layout} claim={claim} mode={colorVisionMode} />
          )}
          {showLastMove && <LastMoveTrace layout={layout} path={lastMovePath} />}
          {chainCapturePath && <ChainPath layout={layout} path={chainCapturePath} />}
          {layout.spaces.map(renderSpace)}
          {travelling && (
            <MovingStack
              key={pendingAnimation.id}
              layout={layout}
              path={travelPath}
              rings={carriedRings}
              marker={pendingAnimation.asMarker ? pendingAnimation.playerNumber : undefined}
              hopMs={pendingAnimation.hopMs}
              mode={colorVisionMode}
              onArrive={finishAnimation}
            />
          )}
          {draggedRings && (
            <div
              ref={dragging.ghostRef}
              className="dragged-stack"
              data-testid="dragged-stack"
              aria-hidden="true"
              style={{
                width: `${(100 / layout.view.width) * 100}%`,
                height: `${(100 / layout.view.height) * 100}%`,
              }}
            >
              <svg viewBox="-50 -50 100 100" className="board-space-art">
                <StackArt rings={draggedRings} mode={colorVisionMode} />
              </svg>
            </div>
          )}
        </div>
      )}
      {leaving && (
        <LeavingRings
          key={leaving.id}
          board={boardContainerRef}
          departure={leaving}
          mode={colorVisionMode}
        />
      )}
      <div className="sr-only" role="status" aria-live="polite" aria-atomic="true">
        {keyAnnouncement ?? selectionAnnouncement}
      </div>
    </div>
  );
};
