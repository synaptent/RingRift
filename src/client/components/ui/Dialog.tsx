import React, { useEffect, useEffectEvent, useRef } from 'react';
import type { usePressGuard } from '../../hooks/useRematchPress';

function tabStops(container: HTMLElement) {
  const candidates = container.querySelectorAll<HTMLElement>(
    'a[href], button, textarea, input, select, details > summary:first-of-type, [tabindex]'
  );
  return Array.from(candidates).filter(
    (node) =>
      node.tabIndex >= 0 &&
      !node.matches(':disabled, [disabled], input[type="hidden"]') &&
      // A closed disclosure keeps only its first summary and its children in the tab order.
      !node.closest('[hidden], [inert], details:not([open]) > :not(summary:first-of-type)')
  );
}

interface DialogLayer {
  container: HTMLElement;
  opener: HTMLElement | null;
}

const openDialogs: DialogLayer[] = [];
let originalOverflow = '';

// The last dialog takes focus and handles Escape. Its backdrop must also
// sit above earlier dialogs, even if it normally has a lower z-index
// (for example, Controls opened with ? while reviewing a finished game).
function alignDialogLayers() {
  const overlays = openDialogs
    .map(({ container }) => container.parentElement)
    .filter((overlay) => overlay !== null);
  for (const overlay of overlays) overlay.style.removeProperty('z-index');
  if (overlays.length < 2) return;

  // Read the utility classes together before applying any overrides.
  const levels = overlays.map(
    (overlay) => Number.parseInt(getComputedStyle(overlay).zIndex, 10) || 0
  );
  for (let i = 1; i < overlays.length; i++) {
    if (levels[i] <= levels[i - 1]) {
      levels[i] = levels[i - 1] + 1;
      overlays[i].style.zIndex = String(levels[i]);
    }
  }
}

/** The return target of the dialog that currently owns keyboard focus. */
export function activeDialogOpener(): HTMLElement | null {
  const top = openDialogs[openDialogs.length - 1];
  return top?.container.contains(document.activeElement) ? top.opener : null;
}

/** Whether page-wide keys may act on this element: no dialog is open, or the last one holds it. */
export function isInTopDialog(element: Element | null): boolean {
  const top = openDialogs[openDialogs.length - 1];
  return !top || top.container.contains(element);
}

/** Remember where to return focus if a control disappears or becomes disabled. */
export function captureFocusReturn(region: HTMLElement | null) {
  if (!region) return null;
  const layer = openDialogs.find(({ opener }) => region.contains(opener));
  if (layer) {
    // Keep focus inside the dialog. Only replace its return path after the update.
    return (target: HTMLElement) => {
      if (!layer.opener?.isConnected || layer.opener.matches(':disabled')) layer.opener = target;
    };
  }
  const opener = document.activeElement;
  if (!opener || !region.contains(opener)) return null;
  return (target: HTMLElement) => {
    const current = document.activeElement;
    if (current === document.body || (current === opener && opener.matches(':disabled'))) {
      target.focus();
    }
  };
}

function registerDialog(container: HTMLElement): DialogLayer {
  const layer = { container, opener: document.activeElement as HTMLElement | null };
  if (openDialogs.length === 0) {
    originalOverflow = document.body.style.overflow;
    document.body.style.overflow = 'hidden';
  }
  openDialogs.push(layer);
  alignDialogLayers();
  return layer;
}

function releaseDialog(layer: DialogLayer) {
  const index = openDialogs.indexOf(layer);
  if (index < 0) return;
  const above = openDialogs[index + 1];
  openDialogs.splice(index, 1);
  alignDialogLayers();

  if (above) {
    // The underlying game can end or navigate away while Help is still open.
    // Transfer its return path without moving focus out of the active dialog.
    if (!above.opener?.isConnected || layer.container.contains(above.opener)) {
      above.opener = layer.opener;
    }
    return;
  }

  const current = openDialogs[openDialogs.length - 1];
  if (!current) document.body.style.overflow = originalOverflow;
  const { opener } = layer;
  if (
    opener?.isConnected &&
    typeof opener.focus === 'function' &&
    (!current || current.container.contains(opener))
  ) {
    opener.focus();
  }
  if (current && !current.container.contains(document.activeElement)) {
    // A live game may have removed or disabled the original trigger.
    for (const node of tabStops(current.container)) {
      node.focus();
      if (document.activeElement === node) break;
    }
  }
}

export interface DialogProps {
  /** A second tap on the opener can land on the dialog or its backdrop. */
  openingGuard?: ReturnType<typeof usePressGuard>['guard'] | undefined;
  isOpen: boolean;
  onClose: (event?: React.MouseEvent) => void;
  /** Role for the dialog element (default: dialog). */
  role?: 'dialog' | 'alertdialog' | undefined;
  /**
   * Optional ID of the element that labels the dialog. When omitted, callers
   * should provide an accessible name via aria-label.
   */
  labelledBy?: string | undefined;
  /** Optional ID of the element that describes the dialog. */
  describedBy?: string | undefined;
  /** Optional accessible label when labelledBy is not provided. */
  ariaLabel?: string | undefined;
  /** When true (default), Escape closes the dialog. */
  closeOnEscape?: boolean | undefined;
  /** When true (default), clicking the backdrop closes the dialog. */
  closeOnBackdropClick?: boolean | undefined;
  /**
   * When provided, focus will be moved to this element when the dialog opens.
   * Otherwise the first focusable element inside the dialog is focused.
   */
  initialFocusRef?: React.RefObject<HTMLElement | null> | undefined;
  /** Optional test id for the fullscreen overlay container. */
  overlayTestId?: string | undefined;
  /** Optional test id for the dialog container. */
  testId?: string | undefined;
  /** Optional extra classes for the fullscreen overlay container. */
  overlayClassName?: string | undefined;
  /** Optional extra classes for the backdrop layer. */
  backdropClassName?: string | undefined;
  /** Optional extra classes for the dialog container. */
  className?: string | undefined;
  /** Optional keydown handler attached to the dialog container. */
  onKeyDown?: React.KeyboardEventHandler<HTMLDivElement> | undefined;
  children: React.ReactNode;
}

export function Dialog({
  openingGuard,
  isOpen,
  onClose,
  labelledBy,
  describedBy,
  ariaLabel,
  role = 'dialog',
  closeOnEscape = true,
  closeOnBackdropClick = true,
  initialFocusRef,
  overlayTestId,
  testId,
  overlayClassName,
  backdropClassName,
  className,
  onKeyDown,
  children,
}: DialogProps) {
  const dialogRef = useRef<HTMLDivElement | null>(null);

  // Live choices rerender with the countdown. Read the current props without
  // restoring focus or unlocking scroll until the dialog actually closes.
  const initialTarget = useEffectEvent(() => initialFocusRef?.current);
  const handleEscape = useEffectEvent((event: KeyboardEvent) => {
    // Escape can cancel a text candidate. Some keyboards report only the IME key code.
    if (!closeOnEscape || event.isComposing || event.keyCode === 229) return;
    event.preventDefault();
    // One press dismisses one layer, even if focus has moved to the next one.
    if (!event.repeat) onClose();
  });

  useEffect(() => {
    if (!isOpen || !dialogRef.current) return;

    const layer = registerDialog(dialogRef.current);

    const focusDialog = () => {
      const initial = initialTarget();
      if (initial && typeof initial.focus === 'function') {
        initial.focus();
        return;
      }

      const el = dialogRef.current;
      if (!el) return;
      tabStops(el)[0]?.focus();
    };

    focusDialog();

    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.defaultPrevented) return;

      if (openDialogs[openDialogs.length - 1] !== layer) return;

      if (event.key === 'Escape') {
        handleEscape(event);
        return;
      }

      if (event.key !== 'Tab') return;

      const el = dialogRef.current;
      if (!el) return;
      const focusable = tabStops(el);
      if (focusable.length === 0) return;

      const first = focusable[0];
      const last = focusable[focusable.length - 1];
      const active = document.activeElement as HTMLElement | null;
      if (!active) return;

      if (!el.contains(active)) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
        return;
      }

      // Review and result dialogs focus a heading before the first tab stop.
      // Leave native navigation alone between stops, including at section headings.
      const edge = event.shiftKey ? first : last;
      const outside = event.shiftKey
        ? Node.DOCUMENT_POSITION_FOLLOWING
        : Node.DOCUMENT_POSITION_PRECEDING;
      if (active === edge || (active.compareDocumentPosition(edge) & outside) !== 0) {
        event.preventDefault();
        (event.shiftKey ? last : first).focus();
      }
    };

    document.addEventListener('keydown', handleKeyDown);

    return () => {
      document.removeEventListener('keydown', handleKeyDown);

      releaseDialog(layer);
    };
  }, [isOpen]);

  if (!isOpen) return null;

  const overlayClasses = [
    'fixed inset-0 flex',
    overlayClassName ?? 'z-50 items-center justify-center',
  ]
    .filter(Boolean)
    .join(' ');

  const backdropClasses = [
    'absolute inset-0 animate-in fade-in duration-150',
    backdropClassName ?? 'bg-black/60 backdrop-blur-sm',
  ]
    .filter(Boolean)
    .join(' ');

  const dialogClasses = ['relative animate-in fade-in zoom-in-95 duration-200', className]
    .filter(Boolean)
    .join(' ');

  return (
    <div
      {...openingGuard}
      className={overlayClasses}
      role="presentation"
      {...(overlayTestId ? { 'data-testid': overlayTestId } : {})}
      onClick={
        closeOnBackdropClick
          ? (event) => {
              if (event.target === event.currentTarget) {
                onClose(event);
              }
            }
          : undefined
      }
    >
      <div
        className={backdropClasses}
        onClick={closeOnBackdropClick ? onClose : undefined}
        aria-hidden="true"
      />
      <div
        ref={dialogRef}
        className={dialogClasses}
        role={role}
        aria-modal="true"
        onKeyDown={onKeyDown}
        {...(labelledBy ? { 'aria-labelledby': labelledBy } : {})}
        {...(describedBy ? { 'aria-describedby': describedBy } : {})}
        {...(!labelledBy && ariaLabel ? { 'aria-label': ariaLabel } : {})}
        {...(testId ? { 'data-testid': testId } : {})}
      >
        {children}
      </div>
    </div>
  );
}
