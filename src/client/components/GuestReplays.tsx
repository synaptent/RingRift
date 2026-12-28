import { useCallback, useEffect, useRef, useState } from 'react';
import { BOARD_CONFIGS } from '../../shared/types/game';
import { listGuestGames, type GuestGameSummary } from '../services/LocalGameStorage';
import { loadGuestReview } from '../services/gameReview';
import { BOARD_CHOICES } from './BoardPicker';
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
  const when =
    date && Number.isFinite(date.getTime())
      ? date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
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
  const [selected, setSelected] = useState<string | null>(null);
  const title = useRef<HTMLHeadingElement>(null);
  const close = useCallback(() => {
    setOpen(false);
    setPage(0);
    setGames(null);
    setError('');
  }, []);
  const back = useCallback(() => setSelected(null), []);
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
            setPage(0);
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
  }, [open, page, attempt]);

  return (
    <>
      <button
        type="button"
        onClick={() => setOpen(true)}
        className="mt-2 text-base font-bold text-ink underline underline-offset-4"
      >
        Saved on this device
      </button>
      {selected !== null ? (
        <GameReviewDialog load={load} onBack={back} backLabel="Back to saves" offline />
      ) : (
        <Dialog
          isOpen={open}
          onClose={close}
          labelledBy="guest-saves-title"
          initialFocusRef={title}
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
            {error ? (
              <div>
                <p role="alert">{error}</p>
                <Button type="button" size="sm" onClick={() => setAttempt((n) => n + 1)}>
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
                        onClick={() => setSelected(game.id)}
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
                  onClick={() => setPage((n) => Math.max(0, n - 1))}
                  disabled={!page}
                >
                  Newer
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => setPage((n) => n + 1)}
                  disabled={!games || games.length <= PAGE}
                >
                  Older
                </Button>
              </div>
            )}
          </div>
        </Dialog>
      )}
    </>
  );
}
