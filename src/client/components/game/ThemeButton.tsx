import { useState } from 'react';
import clsx from 'clsx';
import { preventHeldEnter } from '../../utils/playbackShortcuts';
import { SettingsModal } from '../SettingsModal';
import { Button } from '../ui/Button';

/**
 * Opens the settings, which start with the look and the background. A page that
 * shows the settings itself passes `onOpen`.
 */
export function ThemeButton({
  compact = false,
  onOpen,
  guardDismiss = (close) => close,
}: {
  compact?: boolean;
  onOpen?: () => void;
  guardDismiss?: (close: () => void) => (event?: React.MouseEvent) => void;
}) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <Button
        variant="ghost"
        size="sm"
        className={clsx('min-h-11! min-w-11!', compact && 'max-sm:px-0!')}
        aria-label="Theme and settings"
        onKeyDown={preventHeldEnter}
        title={onOpen ? 'Theme and settings (Ctrl+,)' : 'Theme and settings'}
        onClick={onOpen ?? guardDismiss(() => setOpen(true))}
      >
        <svg className="h-6 w-6" fill="none" viewBox="0 0 24 24" aria-hidden="true">
          <path
            stroke="currentColor"
            strokeWidth={2}
            strokeLinejoin="round"
            d="M12 3a9 9 0 1 0 0 18c1.4 0 2-.9 2-1.9 0-1.3-1-1.6-1-2.8 0-1 .8-1.8 1.8-1.8H17a4 4 0 0 0 4-4C21 6.2 17 3 12 3Z"
          />
          <g fill="currentColor">
            <circle cx="7.5" cy="12" r="1.4" />
            <circle cx="9.5" cy="7.8" r="1.4" />
            <circle cx="14.5" cy="7.3" r="1.4" />
          </g>
        </svg>
        <span className={clsx(compact && 'max-sm:hidden')}>Theme</span>
      </Button>
      {open && <SettingsModal isOpen onClose={guardDismiss(() => setOpen(false))} />}
    </>
  );
}
