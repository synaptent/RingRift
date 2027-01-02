import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  type KeyboardEvent,
  type MouseEvent,
  type RefObject,
} from 'react';
import { usePressGuard } from './useRematchPress';
import type { ClientSandboxEngine } from '../sandbox/ClientSandboxEngine';
import { captureFocusReturn, isInTopDialog } from '../components/ui/Dialog';
import { isPlainKey, isSidebarPlaybackBlocked } from '../utils/playbackShortcuts';

/** Move focus when play replaces the setup screen or a review. */
export function useHistoryReturn(
  view: { engine: ClientSandboxEngine | null; history: boolean; replay: boolean },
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
    if (!view.engine || !restore) return;
    const target = getBoard();
    if (target) restore(target);
  }, [view.engine, view.history, view.replay]);

  // A new game starts at the top. Keep the view on ordinary moves and Undo.
  const resumedEngine = useRef<ClientSandboxEngine | null>(null);
  const loadedFrom = useRef<HTMLElement | null>(null);
  useEffect(() => {
    const opener = loadedFrom.current;
    loadedFrom.current = null;
    if (!view.engine || view.engine === resumedEngine.current) return;
    if (document.scrollingElement) document.scrollingElement.scrollTop = 0;
    // Keep the picker’s return target unless it has scrolled out of view.
    // Otherwise the next key sends the player straight back to Game tools.
    if (!opener || document.activeElement !== opener || !isInTopDialog(opener)) return;
    const { top, bottom } = opener.getBoundingClientRect();
    if (top >= window.innerHeight || bottom < 0) getBoard()?.focus();
  }, [view.engine]);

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

  function backToGame(event?: MouseEvent<HTMLButtonElement>) {
    returnFocus.current = captureFocusReturn(event?.currentTarget ?? null);
    // A recording can cover a rewound board. Return to play in one step.
    stopLoad();
    clearReplay();
    exitHistory();
  }

  // Dismissing the result restores its opener, which may be below the board.
  // Wait for that focus change before scrolling on an explicit board request.
  const reveal = useRef<'board' | 'table' | null>(null);
  function showBoard(event: MouseEvent<HTMLButtonElement>) {
    reveal.current = 'board';
    if (view.history || view.replay) backToGame(event);
  }
  useEffect(() => {
    const request = reveal.current;
    if (!request) return;
    reveal.current = null;
    // In landscape the sticky board can still be visible while the turn
    // instruction has scrolled away. Return to the top of the whole table.
    const target = request === 'table' ? table.current : getBoard();
    if (!target || !isInTopDialog(target)) return;
    // See the board can also return from the scores. Use the top of the
    // board's grid area, even when its sticky child is still on screen.
    const area = target.closest('.game-table-board-area');
    if (request === 'table' || (area && area.getBoundingClientRect().top < 0)) {
      (area ?? target).scrollIntoView?.({ block: 'start', behavior: 'instant' });
    } else {
      target.scrollIntoView?.({ block: 'nearest', inline: 'nearest' });
    }
  });

  const toBoard = useCallback((trigger: HTMLElement | null, cancel: HTMLButtonElement | null) => {
    const restore = captureFocusReturn(trigger) ?? captureFocusReturn(cancel);
    if (!restore) return;
    returnFocus.current = (board) => {
      // Fork and Cancel check can stay mounted until after the new board appears.
      const active = document.activeElement;
      if (active && (active === trigger || active === cancel)) board.focus();
      else restore(board);
    };
  }, []);

  return {
    table: { ref: table, onKeyDown },
    timeline: (remember: (press: MouseEvent<HTMLButtonElement>) => void) => ({
      onExitHistoryView: exitHistory,
      onPointerPlay(press: MouseEvent<HTMLButtonElement>) {
        const board = getBoard();
        if (!board || !isInTopDialog(board)) return;
        const { top, bottom } = board.getBoundingClientRect();
        // At high speed a second tap can reach Undo or the live board.
        remember(press);
        if (top >= 0 && bottom <= window.innerHeight) return;
        // Keep the top bar's playback button in reach if the board fits below it.
        const start = table.current?.getBoundingClientRect().top;
        if (start !== undefined && window.scrollY + start + bottom - top <= window.innerHeight) {
          if (document.scrollingElement) document.scrollingElement.scrollTop = 0;
        } else {
          board.scrollIntoView?.({ block: 'center', behavior: 'instant' });
        }
      },
      onPointerReturn(press: MouseEvent<HTMLButtonElement>) {
        // On phones the live board can be several screens above Game tools.
        // A second tap in the same place must not play on the revealed board.
        remember(press);
        reveal.current = 'table';
        backToGame(press);
      },
    }),
    backToGame,
    showBoard,
    toBoard,
    loadedFrom,
    resumedEngine,
  };
}

/** Keep keyboard navigation inside practice when switching between setup and play. */
export function useSetupFocus(
  fields: RefObject<HTMLFieldSetElement | null>,
  cancel: RefObject<HTMLButtonElement | null>,
  toBoard: ReturnType<typeof useHistoryReturn>['toBoard'],
  reset: () => void
) {
  // A second tap on Change the game can select a different opponent
  // where the button used to be. Keep the press across the view change.
  const { guard, guardDismiss } = usePressGuard();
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
  return { setupFieldset: { ref: trackSetup, ...guard }, changeSetup: guardDismiss(changeSetup) };
}
