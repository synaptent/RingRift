import { type ReactNode, useLayoutEffect, useMemo, useRef } from 'react';
import { formatPosition } from '../../../shared/engine/notation';
import { storedKey } from '../../../shared/engine/positionKeys';
import { positionsEqual, type GameState, type Position } from '../../../shared/types/game';
import type { ClientSandboxEngine } from '../../sandbox/ClientSandboxEngine';
import { TurnGuidePanel, type TurnGuidePanelProps } from '../game/TurnGuidePanel';
import { revealLocalBoard } from '../../hooks/useLineRewardVisibility';
import { describeLastTurn } from '../game/turnGuide';
import { lastTurnScore } from './lastTurnScore';

/** Keep the warning below the controls so a failed write never shifts a landing target. */
export function withSaveWarning(guide: ReactNode, failed: boolean) {
  return (
    <>
      {guide}
      {failed && (
        <p role="status" className="text-base font-semibold text-ink">
          Keep this tab open. Your progress couldn’t be saved.
        </p>
      )}
    </>
  );
}

interface Props extends Omit<
  TurnGuidePanelProps,
  'yourLastScore' | 'lastTurn' | 'phase' | 'panelRef' | 'jumpOffer'
> {
  state: GameState;
  engine: Pick<ClientSandboxEngine, 'getStateAtMoveIndex'> | null;
  placementTargets?: readonly Position[];
  nameOf: (seat: number) => string;
  paused: boolean;
  helpOpen?: boolean;
  playing: boolean;
  showLastTurn: boolean;
  beginner: boolean;
}

/** Only replace a simple placement and move. Keep the full recap for jumps, lines and claims. */
function takeoverMove(state: GameState, engine: NonNullable<Props['engine']>) {
  const { moveHistory: moves, currentPlayer: you } = state;
  if (state.gameStatus !== 'active' || state.currentPhase !== 'ring_placement') return null;
  let end = moves.length - 1;
  const player = moves[end]?.player;
  if (player === you || !state.players.some((p) => p.playerNumber === player && p.type === 'ai')) {
    return null;
  }
  while (
    end >= 0 &&
    moves[end].player === player &&
    (moves[end].type === 'no_line_action' || moves[end].type === 'no_territory_action')
  ) {
    end--;
  }
  const move = moves[end];
  const placement = moves[end - 1];
  if (
    move?.type !== 'move_stack' ||
    move.player !== player ||
    !move.from ||
    move.leaves ||
    placement?.type !== 'place_ring' ||
    placement.player !== player ||
    (placement.placementCount ?? 1) !== 1 ||
    !positionsEqual(placement.to, move.from)
  )
    return null;

  // The live board now has a marker here. A placement alone cannot tell us whose stack it was.
  const before = engine.getStateAtMoveIndex(end - 1);
  if (
    !before ||
    before.id !== state.id ||
    before.currentPlayer !== player ||
    before.currentPhase !== 'ring_placement' ||
    before.moveHistory.length !== end - 1
  )
    return null;
  const { stacks } = before.board;
  const stack = stacks.get(storedKey(stacks, placement.to, before.boardType));
  return stack?.controllingPlayer === you ? move : null;
}

const SIDE_BY_SIDE = '(30rem <= width < 64rem) and (orientation: landscape)';
const READER_INPUT = ['wheel', 'touchmove', 'keydown', 'mousedown'] as const;

// A player can keep tapping the pinned board after scrolling past
// the next instruction or the next player's name and clock.
function revealInstruction(panel: HTMLElement | null, makeRoom: boolean) {
  const guide = panel?.closest<HTMLElement>('.game-table-guide');
  const board = guide?.closest('.game-table')?.querySelector<HTMLElement>('.game-table-board');
  if (!panel || !guide || !board) return;
  const top = guide.getBoundingClientRect().top;
  if (top >= 0 && !makeRoom) return;
  if (document.querySelector('[aria-modal="true"], dialog[open]')) return;
  if (document.activeElement !== document.body && !board.contains(document.activeElement)) return;

  // On a short phone the next player's choices can run past the bottom
  // of the button they replace. Keep the entire board above them.
  if (top >= 0) {
    const heading = panel.querySelector('h2');
    if (!heading) return;
    const bounds = board.getBoundingClientRect();
    // Align the board, since the heading can grow as the clock changes seats.
    if (
      bounds.bottom <= top &&
      bounds.top > 0 &&
      heading.getBoundingClientRect().bottom > window.innerHeight
    ) {
      window.scrollBy({ top: Math.floor(bounds.top), behavior: 'instant' });
    }
    return;
  }

  // Only the side-by-side phone layout starts the guide next to the board.
  // A board already sliding past the end of its sticky area would jump.
  if (!window.matchMedia(SIDE_BY_SIDE).matches) return;
  const bounds = board.getBoundingClientRect();
  const pinned = parseFloat(getComputedStyle(board).top);
  if (Math.abs(bounds.top - pinned) < 1 && bounds.bottom <= window.innerHeight) {
    // Align the guide with the pinned board. Round toward the board staying pinned.
    window.scrollBy({ top: Math.ceil(top - bounds.top), behavior: 'instant' });
  }
}

function useLocalGuide(
  state: GameState,
  engine: Props['engine'],
  title: string,
  helpOpen: boolean,
  playing: boolean
) {
  const panel = useRef<HTMLElement>(null);
  const previous = useRef<{
    engine: Props['engine'];
    seat: number;
    moves: number;
    title: string;
    human: boolean;
  } | null>(null);
  const { currentPlayer: seat, currentPhase: phase } = state;
  const history = state.moveHistory;
  const moves = history.length;
  const human = state.players.some((p) => p.playerNumber === seat && p.type === 'human');
  const jump = phase === 'capture' || phase === 'chain_capture';

  useLayoutEffect(() => {
    const before = previous.current;
    // Keep the outgoing computer seat until the full instruction replaces
    // the short animation heading. Only then can we tell whether it fits.
    const reply = before && !before.human && phase === 'ring_placement';
    if ((helpOpen || (playing && (jump || reply))) && human && before?.engine === engine) return;

    // Declining a jump can end the computer's turn without another animation.
    // Remember the outgoing seat even when only the next player is human.
    previous.current = engine ? { engine, seat, moves, title, human } : null;
    if (!before || before.engine !== engine || !human) return;

    const handoff = before.seat !== seat && moves > before.moves && phase === 'ring_placement';
    // Picking an occupied stack changes the instruction before it records
    // a move. Leave the player's scroll alone while the instruction holds.
    const newStep =
      before.seat === seat &&
      before.title !== title &&
      (phase === 'ring_placement' || phase === 'movement');
    // Consecutive jumps can have the same heading but different choices.
    const nextJump = jump && moves > before.moves;
    if (handoff || newStep || nextJump) {
      const makeRoom = handoff && (!before.human || history[before.moves]?.type === 'skip_capture');
      revealInstruction(panel.current, makeRoom);
    }
  }, [engine, helpOpen, history, human, jump, moves, phase, playing, seat, title]);

  // An exact line goes straight to payment, without a menu. Show that
  // instruction too, keeping the markers or paying stacks on screen.
  const payingLine = history[moves - 1]?.type === 'process_line';
  useLayoutEffect(() => {
    const prompt = panel.current;
    if (!engine || !human || helpOpen || phase !== 'line_processing' || !prompt) return;
    const lineChoice = () => payingLine || prompt.querySelector('[data-line-reward]');
    if (!lineChoice()) return;
    // Don't move a new cell under a repeat tap or interrupt a player who scrolled.
    const start = window.scrollY;
    const timer = window.setTimeout(() => {
      if (window.scrollY === start && lineChoice()) revealInstruction(prompt, true);
    }, 300);
    return () => window.clearTimeout(timer);
  }, [engine, human, helpOpen, payingLine, phase, title]);

  // Turning upright can keep a long reply or hint in view but lose the
  // board beside it, including a marked area or a choice of payment stacks.
  const scoring = phase === 'line_processing' || phase === 'territory_processing';
  // Choosing between lines changes the instruction and mounts the reward
  // menu without leaving line processing. Observe the new prompt on that step.
  const linePrompt = phase === 'line_processing' ? title : null;
  const choosing =
    !!engine &&
    human &&
    // Line choices already accept input while the landing finishes.
    (!playing || phase === 'line_processing') &&
    !helpOpen &&
    // A player can also reach movement by skipping placement to slide a marker.
    (jump || scoring || phase === 'ring_placement' || phase === 'movement');
  useLayoutEffect(() => {
    if (!choosing) return;
    const layout = window.matchMedia(SIDE_BY_SIDE);
    // The board can push an offer entirely below the screen on rotation.
    // Only follow that offer if it was in view beside the board.
    const offer =
      linePrompt !== null
        ? panel.current?.closest('.game-table-guide')?.querySelector('[data-line-reward]')
        : null;
    let visibleBesideBoard = false;
    let visibility: IntersectionObserver | undefined;
    if (offer && typeof IntersectionObserver !== 'undefined') {
      visibility = new IntersectionObserver((entries) => {
        // Two quick changes can arrive together, the latest one last.
        if (layout.matches) visibleBesideBoard = entries[entries.length - 1].isIntersecting;
      });
      visibility.observe(offer);
    }
    let resize: ResizeObserver | undefined;
    const restore = () => {
      if (
        layout.matches ||
        !window.matchMedia('(width < 35rem) and (orientation: portrait)').matches
      )
        return;
      const guide = panel.current?.closest('.game-table-guide');
      // Leave the reader at a focused control or further down at the scores.
      if (!guide || guide.getBoundingClientRect().bottom <= 0) return;
      const table = guide.closest<HTMLElement>('.game-table');
      const focus = document.activeElement;
      const readingBoard = focus === document.body || focus?.closest('.game-table-board');
      if (
        scoring &&
        !table?.querySelector('.decision-pulse-territory, .decision-pulse-elimination')
      ) {
        // A shared marker can have several answers in the guide. Keep the
        // price and free ranges together when they fit on the upright screen.
        const menu = guide.querySelector<HTMLElement>('[data-line-reward]');
        if (
          !menu ||
          (!readingBoard && focus !== menu) ||
          document.querySelector('[aria-modal="true"], dialog[open]')
        )
          return;
        const { top, bottom, height } = menu.getBoundingClientRect();
        const room = window.innerHeight;
        if (bottom <= 0 || (top >= room && !(visibleBesideBoard && offer === menu))) return;
        if (height > room) {
          // The labels can still span an extra row after both frames.
          // Recheck the same offer once it fits, unless the reader moved.
          if (typeof ResizeObserver === 'undefined') return;
          resize = new ResizeObserver((_, observer) => {
            if (menu.getBoundingClientRect().height > window.innerHeight) return;
            observer.disconnect();
            if (menu.isConnected) restore();
          });
          resize.observe(menu);
          // The board can finish resizing before the labels wrap.
          if (table) resize.observe(table);
        } else if (top < 0 || bottom > room) {
          // Leave a little room on either side for late layout shifts.
          window.scrollBy({ top: (top + bottom - room) / 2, behavior: 'instant' });
        }
        return;
      }
      if (readingBoard) {
        revealLocalBoard({ current: table });
      } else if (
        guide.contains(focus) &&
        focus?.matches('fieldset button[aria-pressed="true"]') &&
        !document.querySelector('[aria-modal="true"], dialog[open]')
      ) {
        // A tapped count keeps focus. Put it at the bottom so the board
        // fits above it without leaving the chosen count off screen.
        focus.scrollIntoView({ block: 'end', inline: 'nearest', behavior: 'instant' });
      }
    };
    // The first frame can still use the landscape board height. Let
    // portrait layout and browser scroll anchoring finish before aligning.
    let frame: number | undefined;
    const cancelRestore = () => {
      resize?.disconnect();
      if (frame !== undefined) cancelAnimationFrame(frame);
    };
    const rotate = () => {
      cancelRestore();
      if (layout.matches) return;
      frame = requestAnimationFrame(() => {
        frame = requestAnimationFrame(() => {
          // At large text the menu can already fit while its heading is
          // still wrapping. Measure below the final heading before scrolling.
          if (offer) frame = requestAnimationFrame(restore);
          else restore();
        });
      });
    };
    // The browser also scrolls by itself while labels wrap, so the scroll
    // position cannot tell who moved. Only the reader's own input can.
    layout.addEventListener('change', rotate);
    READER_INPUT.forEach((type) => window.addEventListener(type, cancelRestore, { passive: true }));
    return () => {
      layout.removeEventListener('change', rotate);
      READER_INPUT.forEach((type) => window.removeEventListener(type, cancelRestore));
      visibility?.disconnect();
      cancelRestore();
    };
  }, [choosing, scoring, linePrompt]);
  return panel;
}

export function SandboxTurnGuide({
  state,
  engine,
  placementTargets = [],
  nameOf,
  guide,
  paused,
  helpOpen = false,
  playing,
  showLastTurn,
  beginner,
  actions,
  children,
  ...panel
}: Props) {
  const explain = beginner && showLastTurn && !playing && !paused;
  const score = useMemo(
    () =>
      explain && engine ? lastTurnScore(state, (step) => engine.getStateAtMoveIndex(step)) : null,
    [explain, engine, state]
  );
  const move = useMemo(
    () => (explain && engine ? takeoverMove(state, engine) : null),
    [explain, engine, state]
  );
  let instruction = guide;
  const waitingForChoice =
    playing &&
    showLastTurn &&
    (state.currentPhase === 'territory_processing' ||
      (state.currentPhase === 'line_processing' && guide.linePayment));
  if (waitingForChoice || (playing && showLastTurn && state.currentPhase === 'ring_placement')) {
    // Board presses skip playback until the landing, region or payment
    // targets are ready. Show the price and the choice to decline together.
    instruction = {
      ...guide,
      title: nameOf(state.currentPlayer),
      text: 'Pressing the board skips the animation. Then you can play.',
    };
  }

  // The player may scroll while the landing is still on screen. Reveal
  // the placement instruction when it actually replaces the player's name.
  const panelRef = useLocalGuide(
    state,
    paused ? null : engine,
    instruction.title,
    helpOpen,
    playing
  );

  let takeover: string | null = null;
  if (move) {
    takeover = `${nameOf(move.player)} put its ring on top, so it could move your stack.`;
    // Landing on a marker can cost the computer its top ring and return control to you.
    const { stacks } = state.board;
    const stack = stacks.get(storedKey(stacks, move.to, state.boardType));
    if (
      stack?.controllingPlayer === move.player &&
      placementTargets.some((target) => positionsEqual(target, move.to))
    ) {
      const cell = formatPosition(move.to, {
        boardType: state.boardType,
        squareRankFromBottom: true,
      });
      takeover += ` To take it back, press the stack on ${cell}, then press it again.`;
    }
  }
  const offerJump = state.currentPhase === 'capture';
  return (
    <TurnGuidePanel
      {...panel}
      jumpOffer={offerJump ? actions : null}
      actions={offerJump || waitingForChoice ? null : actions}
      onHelp={waitingForChoice ? undefined : panel.onHelp}
      panelRef={panelRef}
      phase={state.currentPhase}
      guide={
        paused
          ? {
              // The board finishes the turn on show.
              title: playing ? 'Pausing after this turn' : 'Paused',
              text: 'Press Play to go on, or Next move to see one move at a time.',
              topic: null,
            }
          : instruction
      }
      yourLastScore={score}
      lastTurn={
        showLastTurn
          ? (takeover ?? describeLastTurn(state.moveHistory, state.currentPlayer, nameOf))
          : null
      }
    >
      {children}
    </TurnGuidePanel>
  );
}
