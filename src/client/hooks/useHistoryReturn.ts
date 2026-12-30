import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  type KeyboardEvent,
  type MouseEvent,
  type RefObject,
} from 'react';
import { captureFocusReturn, isInTopDialog } from '../components/ui/Dialog';
import { isPlainKey, isSidebarPlaybackBlocked } from '../utils/playbackShortcuts';

/** Move focus when play replaces the setup screen or a review. */
export function useHistoryReturn(
  view: { ready: boolean; history: boolean; replay: boolean },
  exitHistory: () => void,
  stopLoad: () => void,
  clearReplay: () => void
) {
  const table = useRef<HTMLElement>(null);
  const getBoard = () =>
    table.current?.querySelector<HTMLElement>('.board-container[tabindex="0"]');
  const returnFocus = useRef<ReturnType<typeof captureFocusReturn>>(null);

  useLayoutEffect(() => {
    const restore = returnFocus.current;
    returnFocus.current = null;
    if (!view.ready || !restore) return;
    const target = getBoard();
    if (target) restore(target);
  }, [view.ready, view.history, view.replay]);

  // Timeline shortcuts leave grids alone. Escape on this board closes just
  // the visible layer, even when the player has folded away the timeline.
  function onKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.key !== 'Escape' || !(view.history || view.replay)) return;
    if (!isPlainKey(event.nativeEvent) || isSidebarPlaybackBlocked()) return;
    const current = getBoard();
    if (!(event.target instanceof Node) || !current?.contains(event.target)) return;
    event.preventDefault();
    if (event.repeat) return;
    returnFocus.current = captureFocusReturn(current);
    stopLoad();
    if (view.replay) clearReplay();
    else exitHistory();
  }

  function backToGame(event: MouseEvent<HTMLButtonElement>) {
    returnFocus.current = captureFocusReturn(event.currentTarget);
    // A recording can cover a rewound board. Return to play in one step.
    stopLoad();
    clearReplay();
    exitHistory();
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

  return { table: { ref: table, onKeyDown }, backToGame, toBoard };
}

/** Keep keyboard navigation inside practice when switching between setup and play. */
export function useSetupFocus(
  fields: RefObject<HTMLFieldSetElement | null>,
  cancel: RefObject<HTMLButtonElement | null>,
  toBoard: ReturnType<typeof useHistoryReturn>['toBoard'],
  reset: () => void
) {
  const returning = useRef(false);
  function changeSetup() {
    returning.current = true;
    reset();
  }

  // Wait for the result dialog to release focus. The heading cannot start
  // another game if the player is still holding Enter.
  useEffect(() => {
    if (!returning.current) return;
    returning.current = false;
    const title = fields.current?.querySelector('h1');
    if (title && document.activeElement === document.body && isInTopDialog(title)) title.focus();
  });

  const trackSetup = useCallback(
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
  return { trackSetup, changeSetup };
}
