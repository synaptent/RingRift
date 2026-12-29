import { useLayoutEffect, useRef, type MouseEvent } from 'react';
import { captureFocusReturn } from '../components/ui/Dialog';

/** The guide disappears on return. Its keyboard user should land on the live board. */
export function useHistoryReturn(
  viewingHistory: boolean,
  leave: () => void,
  onManualNavigation: () => void
) {
  const table = useRef<HTMLElement>(null);
  const returnFocus = useRef<ReturnType<typeof captureFocusReturn>>(null);

  useLayoutEffect(() => {
    const restore = returnFocus.current;
    returnFocus.current = null;
    if (viewingHistory || !restore) return;
    const board = table.current?.querySelector<HTMLElement>('.board-container[tabindex="0"]');
    if (board) restore(board);
  }, [viewingHistory]);

  function backToGame(event: MouseEvent<HTMLButtonElement>) {
    returnFocus.current = captureFocusReturn(event.currentTarget);
    onManualNavigation();
    leave();
  }

  return { table, backToGame };
}
