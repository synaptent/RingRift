import { useEffect, useState, useRef } from 'react';
import { Button } from './ui/Button';
import { Dialog } from './ui/Dialog';

export interface ResignButtonProps {
  /** Callback when resignation is confirmed */
  onResign: () => void;
  /** Whether the button is disabled (e.g., during API call) */
  disabled?: boolean;
  /** Whether a resignation is currently in progress */
  isResigning?: boolean;
  /**
   * Optional controlled flag for opening the confirmation dialog.
   * When omitted, the component manages its own open state.
   */
  isConfirmOpen?: boolean;
  /** Optional controlled state setter for the confirmation dialog. */
  onConfirmOpenChange?: (isOpen: boolean) => void;
  /** Three or four players: the game goes on without the player who resigns. */
  othersPlayOn?: boolean;
}

/**
 * Resign button with confirmation dialog.
 *
 * Accessibility features:
 * - Dialog has role="alertdialog" for urgent confirmation
 * - Escape key cancels resignation
 * - Focus is restored to the trigger button on close
 */
export function ResignButton({
  onResign,
  disabled,
  isResigning,
  isConfirmOpen: controlledIsConfirmOpen,
  onConfirmOpenChange,
  othersPlayOn = false,
}: ResignButtonProps) {
  const [uncontrolledIsConfirmOpen, setUncontrolledIsConfirmOpen] = useState(false);
  const isConfirmOpen = controlledIsConfirmOpen ?? uncontrolledIsConfirmOpen;
  const setIsConfirmOpen = onConfirmOpenChange ?? setUncontrolledIsConfirmOpen;
  const isUnavailable = Boolean(disabled || isResigning);
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const cancelButtonRef = useRef<HTMLButtonElement | null>(null);

  // The keyboard shortcut can also open the dialog. Drop the request so
  // reconnecting never restores an earlier confirmation.
  useEffect(() => {
    if (isUnavailable && isConfirmOpen) setIsConfirmOpen(false);
  }, [isUnavailable, isConfirmOpen, setIsConfirmOpen]);

  const handleConfirm = () => {
    if (isUnavailable) return;
    setIsConfirmOpen(false);
    onResign();
  };

  const handleCancel = () => {
    setIsConfirmOpen(false);
  };

  return (
    <>
      <Button
        ref={triggerRef}
        variant="secondary"
        size="sm"
        className="min-h-11!"
        onClick={() => setIsConfirmOpen(true)}
        disabled={isUnavailable}
        aria-haspopup="dialog"
        data-testid="resign-button"
      >
        {isResigning ? 'Resigning…' : 'Resign'}
      </Button>

      <Dialog
        isOpen={isConfirmOpen && !isUnavailable}
        onClose={handleCancel}
        role="alertdialog"
        labelledBy="resign-dialog-title"
        describedBy="resign-dialog-description"
        initialFocusRef={cancelButtonRef}
        overlayTestId="resign-dialog-overlay"
        className="mx-4 w-full max-w-sm space-y-4 rounded-2xl bg-raised p-6 text-ink shadow-xl"
      >
        <h2 id="resign-dialog-title" className="text-2xl">
          Resign this game?
        </h2>
        <p id="resign-dialog-description" className="text-soft">
          {othersPlayOn
            ? 'Your rings come off the board and the others play on. You finish below everyone who stays.'
            : 'The game ends now and counts as a loss for you.'}
        </p>
        <div className="flex gap-3 justify-end">
          <Button
            ref={cancelButtonRef}
            variant="secondary"
            size="sm"
            onClick={handleCancel}
            data-testid="resign-cancel-button"
          >
            Keep playing
          </Button>
          <Button
            variant="danger"
            size="sm"
            onClick={handleConfirm}
            data-testid="resign-confirm-button"
          >
            Resign
          </Button>
        </div>
      </Dialog>
    </>
  );
}
