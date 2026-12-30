import { useCallback, useLayoutEffect, useRef, type MouseEvent, type RefObject } from 'react';
import { captureFocusReturn } from '../components/ui/Dialog';

/** Move focus when play replaces the setup screen or a review. */
export function useHistoryReturn(away: boolean, leave: () => void, onManualNavigation: () => void) {
  const table = useRef<HTMLElement>(null);
  const returnFocus = useRef<ReturnType<typeof captureFocusReturn>>(null);

  useLayoutEffect(() => {
    const restore = returnFocus.current;
    returnFocus.current = null;
    if (away || !restore) return;
    const board = table.current?.querySelector<HTMLElement>('.board-container[tabindex="0"]');
    if (board) restore(board);
  }, [away]);

  function backToGame(event: MouseEvent<HTMLButtonElement>) {
    returnFocus.current = captureFocusReturn(event.currentTarget);
    onManualNavigation();
    leave();
  }

  const toBoard = useCallback((trigger: HTMLElement | null, cancel: HTMLButtonElement | null) => {
    const restore = captureFocusReturn(trigger) ?? captureFocusReturn(cancel);
    if (!restore) return;
    returnFocus.current = (board) => {
      // A mounted replay panel removes Fork one effect after the board returns.
      if (trigger && document.activeElement === trigger) board.focus();
      else restore(board);
    };
  }, []);

  return { table, backToGame, toBoard };
}

/** Capture the outgoing setup control while React still has it in the document. */
export function useSetupFocus(
  fields: RefObject<HTMLFieldSetElement | null>,
  cancel: RefObject<HTMLButtonElement | null>,
  toBoard: ReturnType<typeof useHistoryReturn>['toBoard']
) {
  return useCallback(
    (form: HTMLFieldSetElement | null) => {
      if (!form) return;
      fields.current = form;
      return () => {
        toBoard(form, cancel.current);
        fields.current = null;
      };
    },
    [fields, cancel, toBoard]
  );
}
