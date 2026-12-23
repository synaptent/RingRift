import React, { useRef } from 'react';
import { Card } from './ui/Card';
import { Button } from './ui/Button';
import { Badge } from './ui/Badge';
import { Dialog } from './ui/Dialog';

export type BoardControlsOverlayMode = 'backend' | 'sandbox' | 'spectator';

export interface BoardControlsOverlayProps {
  mode: BoardControlsOverlayMode;
  /**
   * When true, indicates that a dedicated touch-controls panel is present
   * (e.g. SandboxTouchControlsPanel). Used to tailor copy for sandbox mode.
   */
  hasTouchControlsPanel?: boolean | undefined;
  /**
   * Optional flags for future sections (AI debug, history, etc.). These are
   * included for forward-compatibility but are currently informational only.
   */
  hasAIDebug?: boolean;
  onClose: () => void;
}

const sectionTitleClass = 'text-sm font-semibold text-slate-100 mb-1 flex items-center gap-2';
const bodyTextClass = 'text-xs text-slate-300';
const listClass = 'list-disc list-inside space-y-1 text-xs text-slate-300';

function ModeBadge({ mode }: { mode: BoardControlsOverlayMode }) {
  if (mode === 'sandbox') {
    return (
      <Badge variant="primary" className="uppercase tracking-wide">
        Sandbox
      </Badge>
    );
  }

  if (mode === 'spectator') {
    return (
      <Badge variant="outline" className="uppercase tracking-wide">
        Spectator
      </Badge>
    );
  }

  return (
    <Badge variant="success" className="uppercase tracking-wide">
      Backend game
    </Badge>
  );
}

function BasicControlsSection({ mode }: { mode: BoardControlsOverlayMode }) {
  return (
    <section
      aria-label="Basic board controls"
      data-testid="board-controls-basic-section"
      className="space-y-2"
    >
      <h3 className={sectionTitleClass}>Basic mouse / touch controls</h3>
      <ul className={listClass}>
        <li>
          Click or tap a cell to select a stack or empty space. The Selection panel shows details
          for the currently selected cell.
        </li>
        <li>
          Click or tap a <span className="text-emerald-300 font-semibold">highlighted</span>{' '}
          destination to apply a move (placement, movement, capture, or territory action).
        </li>
        {mode === 'backend' ? (
          <li>
            During <span className="font-semibold">ring placement</span>, highlighted cells show
            legal ring locations. An empty cell may offer several counts. Select the same cell again
            to cycle through legal counts. Select a landing to place and move together, or use Place
            to choose your move separately. Cancel or Esc clears the preview.
          </li>
        ) : (
          <li>
            Click or tap the selected cell again to cancel the selection and clear highlights.
          </li>
        )}
        {mode === 'sandbox' && (
          <li>
            During <span className="font-semibold">ring placement</span>, highlighted cells show
            legal ring locations. Use single-click/tap for the canonical placement; right-click or
            long-press can open an advanced ring-count prompt on desktop.
          </li>
        )}
        {mode === 'spectator' && (
          <li>
            As a spectator the board is read-only: you can click cells to inspect stacks, but cannot
            submit moves.
          </li>
        )}
      </ul>
    </section>
  );
}

function KeyboardShortcutsSection({ mode }: { mode: BoardControlsOverlayMode }) {
  const showResign = mode === 'backend';

  return (
    <section
      aria-label="Keyboard shortcuts"
      data-testid="board-controls-keyboard-section"
      className="space-y-2"
    >
      <h3 className={sectionTitleClass}>Keyboard shortcuts (desktop)</h3>
      <ul className={listClass}>
        <li>
          <span className="font-mono text-slate-100">Arrow keys</span> – move focus around the
          board. The focused cell is outlined in amber.
        </li>
        <li>
          <span className="font-mono text-slate-100">Enter</span> /{' '}
          <span className="font-mono text-slate-100">Space</span> – activate the focused cell (same
          as clicking it).
        </li>
        <li>
          <span className="font-mono text-slate-100">Esc</span> – clear the current selection when
          the overlay is closed, or close this help overlay when it is open.
        </li>
        <li>
          <span className="font-mono text-slate-100">?</span>{' '}
          <span className="text-slate-400">(Shift&nbsp;+&nbsp;/)</span> – toggle this Board Controls
          & Shortcuts overlay.
        </li>
        {showResign && (
          <li>
            <span className="font-mono text-slate-100">R</span> – resign (backend games only).
          </li>
        )}
        <li>
          <span className="font-mono text-slate-100">M</span> – toggle sound/mute.
        </li>
        <li>
          <span className="font-mono text-slate-100">F</span> – toggle fullscreen.
        </li>
        <li>
          <span className="font-mono text-slate-100">Tab</span> – in decision dialogs, move between
          options. Use <span className="font-mono text-slate-100">Enter</span> or{' '}
          <span className="font-mono text-slate-100">Space</span> to select.
        </li>
        <li>
          <span className="font-mono text-slate-100">↑ / ↓</span> – in decision dialogs, navigate
          between options with arrow keys.
        </li>
      </ul>
      {mode !== 'spectator' && (
        <p className={bodyTextClass}>
          Keyboard navigation allows you to play RingRift entirely without a mouse. Focus indicators
          are high contrast and respect system preferences for reduced motion.
        </p>
      )}
    </section>
  );
}

function BackendTouchSection({
  hasTouchControlsPanel,
}: {
  hasTouchControlsPanel?: boolean | undefined;
}) {
  return (
    <section
      aria-label="Backend touch controls"
      data-testid="board-controls-backend-touch-section"
      className="space-y-2"
    >
      <h3 className={sectionTitleClass}>Online game touch controls</h3>
      <ul className={listClass}>
        <li>
          <span className="font-semibold">Single tap</span> a cell to select it and see valid move
          destinations highlighted in green.
        </li>
        <li>
          <span className="font-semibold">Long-press</span> a cell for advanced options during ring
          placement (open ring count dialog on supported phases).
        </li>
        <li>
          Tap a <span className="text-emerald-300 font-semibold">highlighted</span> destination to
          submit your move. The game automatically advances through phases.
        </li>
        <li>
          During <span className="font-semibold">capture decisions</span>, highlighted cells show
          valid landing positions. Tap one to choose your capture direction.
        </li>
      </ul>

      {hasTouchControlsPanel && (
        <div className="mt-3 space-y-1">
          <h4 className="text-xs font-semibold text-slate-100">Touch controls panel</h4>
          <ul className={listClass}>
            <li>
              <span className="font-semibold">Clear selection</span> – reset current selection and
              hide move highlights.
            </li>
            <li>
              <span className="font-semibold">Skip actions</span> – when available, skip optional
              phases like capture, territory processing, or recovery.
            </li>
            <li>
              <span className="font-semibold">Show valid targets</span> – toggle green overlays on
              legal destinations for the selected stack.
            </li>
            <li>
              <span className="font-semibold">Show movement grid</span> – toggle movement graph
              overlay showing board geometry.
            </li>
          </ul>
        </div>
      )}
    </section>
  );
}

function SandboxTouchSection({
  hasTouchControlsPanel,
}: {
  hasTouchControlsPanel?: boolean | undefined;
}) {
  return (
    <section
      aria-label="Sandbox touch controls"
      data-testid="board-controls-sandbox-section"
      className="space-y-2"
    >
      <h3 className={sectionTitleClass}>Sandbox touch controls</h3>
      <ul className={listClass}>
        <li>
          <span className="font-semibold">Single tap</span> an empty cell during ring placement to
          place one ring there (when legal) and highlight that stack's legal movement targets.
        </li>
        <li>
          <span className="font-semibold">Double tap</span> an empty cell during ring placement to
          request a two-ring placement. If the engine rejects the multi-ring placement, it falls
          back to a single ring when possible.
        </li>
        <li>
          Tapping an existing stack during placement adds a single ring to that stack (when legal)
          and then highlights its legal movement options.
        </li>
        <li>
          During movement/capture, tap a stack once to select it, then tap any{' '}
          <span className="text-emerald-300 font-semibold">highlighted</span> destination to move or
          continue a capture chain. Tapping the selected stack again clears selection.
        </li>
      </ul>

      {hasTouchControlsPanel && (
        <div className="mt-3 space-y-1">
          <h4 className="text-xs font-semibold text-slate-100">Sandbox touch controls panel</h4>
          <ul className={listClass}>
            <li>
              <span className="font-semibold">Clear selection</span> – reset the current selection
              and remove all highlighted targets. This does not undo committed moves.
            </li>
            <li>
              <span className="font-semibold">Finish move</span> – explicitly finish the current
              move segment and clear highlights once you are satisfied with the move.
            </li>
            <li>
              <span className="font-semibold">Undo last segment</span> – reserved for future support
              for undoing individual capture segments once exposed by the sandbox engine.
            </li>
            <li>
              <span className="font-semibold">Show valid targets</span> – toggle bright green
              overlays on all legal destinations for the selected stack.
            </li>
            <li>
              <span className="font-semibold">Show movement grid</span> – toggle a faint movement
              graph overlay that shows board geometry and adjacency.
            </li>
          </ul>
        </div>
      )}
    </section>
  );
}

export const BoardControlsOverlay: React.FC<BoardControlsOverlayProps> = ({
  mode,
  hasTouchControlsPanel,
  hasAIDebug: _hasAIDebug, // currently unused but kept for forward-compatibility
  onClose,
}) => {
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);

  const title =
    mode === 'sandbox' ? 'Sandbox board controls & shortcuts' : 'Board controls & shortcuts';

  const description =
    mode === 'sandbox'
      ? 'How to tap, drag, and use the sandbox touch controls panel while experimenting locally.'
      : 'How to select stacks, apply moves, and use keyboard shortcuts during online games.';

  return (
    <Dialog
      isOpen
      onClose={onClose}
      labelledBy="board-controls-title"
      describedBy="board-controls-description"
      overlayTestId="board-controls-overlay"
      overlayClassName="z-40 items-center justify-center"
      backdropClassName="bg-slate-950/70 backdrop-blur-sm"
      initialFocusRef={closeButtonRef}
      className="mx-4 max-h-[92dvh] w-full min-w-0 max-w-3xl overflow-y-auto overscroll-contain rounded-2xl"
    >
      <Card padded={false} className="space-y-5 px-4 pb-5 sm:px-5">
        <div className="sticky top-0 z-10 -mx-4 flex items-center justify-between gap-3 border-b border-slate-700 bg-slate-900 px-4 py-2 sm:-mx-5 sm:px-5">
          <h2
            id="board-controls-title"
            className="text-sm font-semibold tracking-tight text-slate-50 sm:text-lg"
          >
            {title}
          </h2>
          <div className="flex items-center gap-2">
            <ModeBadge mode={mode} />
            <Button
              variant="ghost"
              size="sm"
              aria-label="Close board controls"
              onClick={onClose}
              data-testid="board-controls-close-button"
              ref={closeButtonRef}
              className="h-7 w-7 rounded-full border border-slate-600 text-sm leading-none text-slate-200 hover:bg-slate-800/80"
            >
              ✕
            </Button>
          </div>
        </div>

        <p id="board-controls-description" className="text-xs text-slate-300">
          {description}
        </p>
        <div className="grid gap-5 md:grid-cols-2">
          <div className="space-y-4">
            <BasicControlsSection mode={mode} />
            <KeyboardShortcutsSection mode={mode} />
          </div>

          <div className="space-y-4">
            {mode === 'backend' && (
              <BackendTouchSection hasTouchControlsPanel={hasTouchControlsPanel} />
            )}
            {mode === 'sandbox' && (
              <SandboxTouchSection hasTouchControlsPanel={hasTouchControlsPanel} />
            )}
          </div>
        </div>

        <p className={`${bodyTextClass} mt-1`}>
          This overlay is informational only: it does not change game rules or submit moves. All
          rules semantics remain in the backend GameEngine and ClientSandboxEngine orchestrator
          paths documented elsewhere in the app.
        </p>
      </Card>
    </Dialog>
  );
};
