import { useCallback, useLayoutEffect, useRef } from 'react';
import { toast } from 'react-hot-toast';
import type { ClientSandboxEngine } from '../../sandbox/ClientSandboxEngine';
import { SaveStateDialog, type SaveStateDialogProps } from '../SaveStateDialog';

// A scroll by the player. Closing a phone's keyboard also scrolls the page, but must
// leave the confirmation up.
const SCROLLS = ['touchmove', 'wheel'] as const;

type Props = Omit<SaveStateDialogProps, 'onSaved'> & {
  scope: {
    engine: ClientSandboxEngine | null;
    showAdvancedSidebarPanels: boolean;
    showScenarioPicker: boolean;
  };
};

/** Keep a manual save confirmation with the tools that opened the dialog. */
export function SandboxSaveDialog({ scope, ...dialog }: Props) {
  const { engine, showAdvancedSidebarPanels, showScenarioPicker } = scope;
  const saved = useRef<string | null>(null);
  const clear = useCallback(() => {
    if (saved.current) toast.remove(saved.current);
    saved.current = null;
  }, []);

  // Closing the form itself should leave the confirmation up. Replacing the
  // game, hiding More, opening Load or switching accounts should clear it.
  useLayoutEffect(() => {
    return () => {
      for (const scroll of SCROLLS) window.removeEventListener(scroll, clear);
      clear();
    };
  }, [engine, showAdvancedSidebarPanels, showScenarioPicker, clear]);

  return (
    <SaveStateDialog
      {...dialog}
      onSaved={({ name }) => {
        const id = saved.current;
        saved.current = toast.success(`Saved state: ${name}`, id ? { id } : undefined);
        // A player can also scroll back to Undo while More stays open.
        for (const scroll of SCROLLS)
          window.addEventListener(scroll, clear, { once: true, passive: true });
      }}
    />
  );
}
