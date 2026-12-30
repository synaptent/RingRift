import { useRef } from 'react';
import { captureFocusReturn } from '../components/ui/Dialog';

const WARNING = Symbol('list warning');

/** Follow the same game between a seat check, waiting card and active list.
 * Land on text so releasing a held key cannot submit a new action. */
export function useLobbyFocus() {
  const targets = useRef(new Map<string | typeof WARNING, HTMLElement>());
  const listHeading = useRef<HTMLHeadingElement>(null);

  const roomFocus = (id: string | typeof WARNING) => {
    const trackAction = (node: HTMLElement | null) => {
      if (!node) return;
      return () => {
        const restore = captureFocusReturn(node);
        if (!restore) return;
        // Resolve after React attaches the new row, including in a different list.
        queueMicrotask(() => {
          // If the room disappeared, explain a failed lookup or return
          // to the list. A neighboring game's action is never a fallback.
          const target =
            targets.current.get(id) ?? targets.current.get(WARNING) ?? listHeading.current;
          if (!node.isConnected && target?.isConnected) restore(target);
        });
      };
    };
    const titleRef = (node: HTMLElement | null) => {
      if (!node) return;
      const rows = targets.current;
      rows.set(id, node);
      const detach = trackAction(node);
      return () => {
        if (rows.get(id) === node) rows.delete(id);
        detach?.();
      };
    };
    return { titleRef, trackAction };
  };
  return { roomFocus, warningRef: roomFocus(WARNING).titleRef, listHeading };
}
