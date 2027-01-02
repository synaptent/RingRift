/**
 * SettingsModal - Global settings modal accessible from the navigation bar
 *
 * Provides access to accessibility settings and other user preferences.
 * Can be opened via the gear icon in the navbar or keyboard shortcut.
 */

import { useRef } from 'react';
import { preventHeldEnter } from '../utils/playbackShortcuts';
import { AccessibilitySettingsPanel } from './AccessibilitySettingsPanel';
import { SoundSettingsPanel } from './SoundSettingsPanel';
import { ThemeSettingsPanel } from './ThemeSettingsPanel';
import { Dialog } from './ui/Dialog';

interface SettingsModalProps {
  isOpen: boolean;
  onClose: (event?: React.MouseEvent) => void;
}

export function SettingsModal({ isOpen, onClose }: SettingsModalProps) {
  const closeButtonRef = useRef<HTMLButtonElement>(null);

  return (
    <Dialog
      isOpen={isOpen}
      onClose={onClose}
      labelledBy="settings-modal-title"
      initialFocusRef={closeButtonRef}
      className="relative w-full max-w-lg mx-4 max-h-[90vh] overflow-y-auto rounded-2xl bg-ground text-ink shadow-2xl"
    >
      {/* Header */}
      <div className="sticky top-0 z-10 flex items-center justify-between bg-ground px-4 pt-4 pb-2 sm:px-6">
        <h2 id="settings-modal-title" className="text-2xl">
          Settings
        </h2>
        <button
          ref={closeButtonRef}
          type="button"
          onClick={onClose}
          className="grid h-11 w-11 place-items-center rounded-xl hover:bg-raised"
          aria-label="Close settings"
          onKeyDown={preventHeldEnter}
        >
          <svg className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M6 18L18 6M6 6l12 12"
            />
          </svg>
        </button>
      </div>

      {/* Content */}
      <div className="grid gap-6 px-4 pt-2 pb-6 sm:px-6">
        <ThemeSettingsPanel />
        <hr className="border-line" />
        <SoundSettingsPanel />
        <hr className="border-line" />
        <AccessibilitySettingsPanel />
      </div>
    </Dialog>
  );
}

export default SettingsModal;
