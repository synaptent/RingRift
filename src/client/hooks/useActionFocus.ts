import { useCallback, useRef } from 'react';
import { captureFocusReturn } from '../components/ui/Dialog';

/** Keep the keyboard on the current heading without arming a replacement action. */
export function useActionFocus() {
  const titleRef = useRef<HTMLHeadingElement>(null);
  const trackAction = useCallback((control: HTMLElement | null) => {
    if (!control) return;
    return () => {
      const title = titleRef.current;
      if (!title) return;
      const restore = captureFocusReturn(control);
      if (!restore) return;
      // React detaches the ref before removing the focused element.
      queueMicrotask(() => {
        if (!control.isConnected && title.isConnected) restore(title);
      });
    };
  }, []);
  return { titleRef, trackAction };
}
