import { useRef } from 'react';
import { preventHeldEnter } from '../utils/playbackShortcuts';
import { Button } from './ui/Button';
import { Dialog, type DialogProps } from './ui/Dialog';

export type BoardControlsOverlayMode = 'backend' | 'sandbox' | 'spectator';

export interface BoardControlsOverlayProps {
  /** On a phone, Close can appear right under the button that opened the controls. */
  openingGuard?: DialogProps['openingGuard'];
  /** An online game, a game on this device, or an online game being watched. */
  mode: BoardControlsOverlayMode;
  showValidTargets?: boolean;
  onClose: (event?: React.MouseEvent) => void;
}

function Key({ children }: { children: string }) {
  return (
    <kbd className="inline-block min-w-8 rounded-md border border-line bg-raised px-2 py-0.5 text-center font-display text-sm font-bold text-ink">
      {children}
    </kbd>
  );
}

const PLACING: Record<BoardControlsOverlayMode, string | null> = {
  sandbox:
    'Press an empty space to place a ring. Press it again to add a ring, up to three before you move. Hold a finger down or right-click to choose how many first. Use Undo to take back the placement.',
  backend:
    'To change the ring count, press the same space again. While the rings are still a preview, choose Take it back or press Esc to cancel.',
  spectator: null,
};

const KEYS: ReadonlyArray<{
  keys: readonly string[];
  does: string;
  only?: 'play' | 'backend' | 'sandbox';
}> = [
  { keys: ['Arrow keys'], does: 'Move around the board' },
  { keys: ['Enter', 'Space'], does: 'Press the outlined space', only: 'play' },
  { keys: ['Esc'], does: 'Clear your selection when free to choose another stack', only: 'play' },
  { keys: ['Ctrl+Z', '⌘Z'], does: 'Take back your last move', only: 'sandbox' },
  { keys: ['Home', 'End'], does: 'Go to the first or last space' },
  { keys: ['M'], does: 'Turn sound on or off' },
  { keys: ['F'], does: 'Fill the screen' },
  { keys: ['R'], does: 'Resign', only: 'backend' },
  { keys: ['?'], does: 'Open or close this list' },
];

/** How to work the board, opened from the "?" button or the ? key. */
export function BoardControlsOverlay({
  mode,
  onClose,
  openingGuard,
  showValidTargets = true,
}: BoardControlsOverlayProps) {
  const closeButtonRef = useRef<HTMLButtonElement | null>(null);
  const keys = KEYS.filter(
    ({ only }) => !only || only === mode || (only === 'play' && mode !== 'spectator')
  );

  return (
    <Dialog
      isOpen
      openingGuard={openingGuard}
      onClose={onClose}
      labelledBy="board-controls-title"
      overlayTestId="board-controls-overlay"
      overlayClassName="z-40 items-center justify-center"
      backdropClassName="bg-black/60"
      initialFocusRef={closeButtonRef}
      className="@container mx-[min(4vw,1rem)] max-h-[92dvh] w-full min-w-0 max-w-lg overflow-y-auto overscroll-contain rounded-2xl bg-ground text-ink wrap-anywhere"
    >
      <div className="sticky top-0 z-10 flex items-center justify-between gap-2 bg-ground px-[min(4vw,1rem)] py-2">
        <h2 id="board-controls-title" className="text-lg @min-[11rem]:text-2xl">
          Controls
        </h2>
        <Button
          variant="ghost"
          size="sm"
          className="min-h-11! min-w-11! shrink-0"
          aria-label="Close board controls"
          onClick={onClose}
          onKeyDown={preventHeldEnter}
          data-testid="board-controls-close-button"
          ref={closeButtonRef}
        >
          ✕
        </Button>
      </div>

      <div className="grid gap-6 px-[min(5vw,1.25rem)] pb-6">
        <section className="grid gap-2" data-testid="board-controls-basic-section">
          <h3 className="text-lg">Mouse or touch</h3>
          {mode === 'spectator' ? (
            <p className="text-soft">You are watching, so the board does not respond.</p>
          ) : (
            <>
              <p className="text-soft">
                {showValidTargets
                  ? 'Press a marked space to use it, or drag a stack there.'
                  : 'Move marks are off. Press where you want to land, or drag your stack there.'}{' '}
                After you place rings, you must move that stack.
              </p>
              <p className="text-soft">{PLACING[mode]}</p>
            </>
          )}
        </section>

        <section className="grid gap-2" data-testid="board-controls-keyboard-section">
          <h3 className="text-lg">Keyboard</h3>
          <dl className="grid grid-cols-1 items-center gap-x-4 gap-y-2 @min-[17rem]:grid-cols-[auto_1fr]">
            {keys.map(({ keys: names, does }) => (
              <div key={does} className="contents">
                <dt className="flex flex-wrap gap-1.5">
                  {names.map((name) => (
                    <Key key={name}>{name}</Key>
                  ))}
                </dt>
                <dd className="text-soft @max-[17rem]:mb-2">{does}</dd>
              </div>
            ))}
          </dl>
        </section>
      </div>
    </Dialog>
  );
}
