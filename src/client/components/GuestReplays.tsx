import { useCallback, useEffect, useRef, useState } from 'react';
import { BOARD_CONFIGS } from '../../shared/types/game';
import { listGuestGames, type GuestGameSummary } from '../services/LocalGameStorage';
import { loadGuestReview } from '../services/gameReview';
import { BOARD_CHOICES } from './BoardPicker';
import { preventHeldEnter } from '../utils/playbackShortcuts';
import { GameReviewDialog } from './GameReviewDialog';
import { Dialog } from './ui/Dialog';
import { Button } from './ui/Button';

const PAGE = 8;
const LIST_TIMEOUT_MS = 30_000;

function SaveSummary({ game }: { game: GuestGameSummary }) {
  // IndexedDB summaries can predate the current metadata format. The full
  // review reader still checks the recording before showing a board.
  const { boardType, numPlayers, totalMoves, createdAt } = game;
  const details =
    typeof boardType === 'string' &&
    Object.prototype.hasOwnProperty.call(BOARD_CONFIGS, boardType) &&
    Number.isInteger(numPlayers) &&
    numPlayers >= 2 &&
    numPlayers <= 4 &&
    Number.isSafeInteger(totalMoves) &&
    totalMoves >= 0;
  const date = typeof createdAt === 'string' ? new Date(createdAt) : null;
  const board = BOARD_CHOICES.find(({ value }) => value === boardType)?.name;
  // Undo can produce two endings with the same move count in the same minute.
  const when =
    date && Number.isFinite(date.getTime())
      ? date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'medium' })
      : 'Date not known';
  return (
    <>
      <span className="font-display font-bold">
        {details ? `${board ?? boardType}, ${numPlayers} players` : 'Saved game'}
      </span>
      <span className="text-soft">
        {when}
        {details && `, ${totalMoves} ${totalMoves === 1 ? 'move' : 'moves'}`}
      </span>
    </>
  );
}

export function GuestReplays() {
  const [open, setOpen] = useState(false);
  const [page, setPage] = useState(0);
  const [games, setGames] = useState<GuestGameSummary[] | null>(null);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  // Review replaces the list. Remember the save by ID so either way back
  // restores the right button even when several summaries look alike.
  const [selection, setSelection] = useState<{ id: string; reviewing: boolean } | null>(null);
  const selected = selection?.id;
  const saveButton = useRef<HTMLButtonElement>(null);
  const title = useRef<HTMLHeadingElement>(null);
  const results = useRef<HTMLDivElement>(null);
  const readPage = useCallback(
    (next: number) => {
      // Retry and the pager can disappear or become disabled. Keep Tab one
      // step from the new saves without taking focus back from Close.
      const region = results.current;
      if (region?.contains(document.activeElement)) region.focus();
      setSelection(null);
      if (next === page) setAttempt((n) => n + 1);
      else setPage(next);
    },
    [page]
  );
  const close = useCallback(() => {
    setOpen(false);
    setSelection(null);
    setPage(0);
    setGames(null);
    setError('');
  }, []);
  const back = useCallback(() => {
    setSelection((current) => current && { ...current, reviewing: false });
  }, []);
  const load = useCallback(() => {
    if (!selected) {
      return Promise.reject(new Error('No saved game selected.'));
    }
    return loadGuestReview(selected);
  }, [selected]);

  useEffect(() => {
    if (!open) return;
    let active = true;
    setGames(null);
    setError('');
    // Opening the database has its own deadline, but reading a page can
    // stall after open. Ignore a late result even if the same page is retried.
    const timer = window.setTimeout(() => {
      active = false;
      setError('Finding saved games took too long.');
    }, LIST_TIMEOUT_MS);
    void listGuestGames(page * PAGE, PAGE + 1)
      .then(
        (rows) => {
          if (!active) return;
          // Saves can disappear between reads. Only the newest page can
          // establish that the browser has no games left.
          if (page > 0 && rows.length === 0) {
            readPage(0);
            return;
          }
          setGames(rows);
        },
        () => {
          if (active) setError('This browser could not open the saved games.');
        }
      )
      .finally(() => window.clearTimeout(timer));
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [open, page, attempt, readPage]);

  return (
    <>
      <button
        type="button"
        onKeyDown={preventHeldEnter}
        onClick={() => setOpen(true)}
        className="mt-2 text-base font-bold text-ink underline underline-offset-4"
      >
        Saved on this device
      </button>
      {selection?.reviewing ? (
        <GameReviewDialog load={load} onBack={back} backLabel="Back to saves" offline />
      ) : (
        <Dialog
          isOpen={open}
          onClose={close}
          labelledBy="guest-saves-title"
          initialFocusRef={selection ? saveButton : title}
          className="mx-3 max-h-[90dvh] w-full max-w-md overflow-auto rounded-2xl bg-ground text-ink shadow-xl"
        >
          <div className="p-4">
            <div className="flex items-center justify-between gap-2">
              <h2
                id="guest-saves-title"
                ref={title}
                tabIndex={-1}
                className="text-2xl focus:outline-none"
              >
                Saved on this device
              </h2>
              <Button size="sm" variant="secondary" onClick={close}>
                Close
              </Button>
            </div>
            <p className="my-3 text-soft">
              These games are kept in this browser only. Anyone who uses it can open them, and
              clearing its site data deletes them.
            </p>
            <div
              role="region"
              aria-label={`Saved games, page ${page + 1}`}
              ref={results}
              tabIndex={-1}
            >
              {error ? (
                <div>
                  <p role="alert">{error}</p>
                  <Button type="button" size="sm" onClick={() => readPage(page)}>
                    Try again
                  </Button>
                </div>
              ) : !games ? (
                <p role="status">Finding saved games…</p>
              ) : games.length === 0 ? (
                <p role="status">
                  No saved games yet. Finish a game with saving on and it will be here.
                </p>
              ) : (
                <ul className="space-y-2">
                  {games.slice(0, PAGE).map((game, index) =>
                    typeof game?.id !== 'string' || !game.id.trim() ? (
                      <li key={`invalid-${index}`} className="p-3 text-soft">
                        This save cannot be opened.
                      </li>
                    ) : (
                      <li key={`game-${game.id}`}>
                        <button
                          type="button"
                          ref={game.id === selected ? saveButton : undefined}
                          onKeyDown={preventHeldEnter}
                          onClick={() => setSelection({ id: game.id, reviewing: true })}
                          className="flex w-full flex-col items-start rounded-xl bg-raised px-4 py-2.5 text-left hover:bg-line"
                        >
                          <SaveSummary game={game} />
                        </button>
                      </li>
                    )
                  )}
                </ul>
              )}
              {(page > 0 || (games?.length ?? 0) > PAGE) && (
                <div className="mt-3 flex justify-between">
                  <Button
                    type="button"
                    size="sm"
                    variant="secondary"
                    onClick={() => readPage(Math.max(0, page - 1))}
                    disabled={!page}
                  >
                    Newer
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => readPage(page + 1)}
                    disabled={!games || games.length <= PAGE}
                  >
                    Older
                  </Button>
                </div>
              )}
            </div>
          </div>
        </Dialog>
      )}
    </>
  );
}
