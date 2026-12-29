import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  MAX_RGN_IMPORT_BYTES,
  NotationParseError,
  replayGameNotation,
  type ReplayedNotationGame,
} from '../../shared/engine/gameNotation';
import { serializeGameState } from '../../shared/engine/contracts/serialization';
import type { LoadableScenario } from '../sandbox/scenarioTypes';
import type { GameReview } from '../services/gameReview';
import { GameReviewDialog } from './GameReviewDialog';
import { Dialog } from './ui/Dialog';
import { Button } from './ui/Button';

export const SAMPLE_HEX8_RGN = `[Format "RGN/1"]
[Board "hex8"]
[Players "2"]
[Event "Hex8 Sample Opening"]
[Result "*"]

1. P1:R e5
2. P1:M e5-f5
3. P1:NL
4. P1:NT
5. P2:R d5
6. P2:M d5-c5
7. P2:SC
8. P2:NL
9. P2:NT
*`;

export interface NotationImportButtonProps {
  onImportScenario?: (scenario: LoadableScenario) => void;
}

export function NotationImportButton({ onImportScenario }: NotationImportButtonProps) {
  const [open, setOpen] = useState(false);
  const [text, setText] = useState('');
  const [error, setError] = useState('');
  const [replayed, setReplayed] = useState<ReplayedNotationGame | null>(null);
  const [reviewing, setReviewing] = useState(false);
  const titleRef = useRef<HTMLHeadingElement>(null);

  // Ignore events already queued when a file is superseded or the dialog closes.
  const pendingRead = useRef<FileReader | null>(null);
  const cancelRead = useCallback(() => {
    const reader = pendingRead.current;
    pendingRead.current = null;
    if (reader && reader.readyState === FileReader.LOADING) reader.abort();
  }, []);
  useEffect(() => cancelRead, [cancelRead]);

  const reset = useCallback(() => {
    cancelRead();
    setError('');
    setReplayed(null);
    setReviewing(false);
  }, [cancelRead]);

  const close = useCallback(() => {
    setOpen(false);
    reset();
  }, [reset]);

  const validateAndPreview = useCallback(
    (sourceText: string) => {
      reset();
      try {
        const result = replayGameNotation(sourceText);
        setReplayed(result);
      } catch (err) {
        if (err instanceof NotationParseError) {
          setError(err.message);
        } else {
          setError(err instanceof Error ? err.message : 'Failed to parse game notation.');
        }
      }
    },
    [reset]
  );

  const handleFileUpload = useCallback(
    (event: React.ChangeEvent<HTMLInputElement>) => {
      const file = event.target.files?.[0];
      if (!file) return;
      event.currentTarget.value = '';
      reset();
      if (file.size > MAX_RGN_IMPORT_BYTES) {
        setError(
          `File is too large (${Math.ceil(file.size / 1024)} KB). Maximum supported RGN size is 1 MB.`
        );
        return;
      }
      const reader = new FileReader();
      pendingRead.current = reader;
      reader.onload = () => {
        if (pendingRead.current !== reader) return;
        pendingRead.current = null;
        const content = typeof reader.result === 'string' ? reader.result : '';
        setText(content);
        validateAndPreview(content);
      };
      const failRead = () => {
        if (pendingRead.current !== reader) return;
        pendingRead.current = null;
        setError('Could not read the selected file.');
      };
      reader.onerror = failRead;
      reader.onabort = failRead;
      try {
        reader.readAsText(file);
      } catch {
        failRead();
      }
    },
    [reset, validateAndPreview]
  );

  const reviewLoader = useCallback(async (): Promise<GameReview> => {
    if (!replayed) throw new Error('No imported game is loaded.');
    return {
      moves: replayed.moves,
      boardAt: (step) => (Number.isInteger(step) ? (replayed.states[step]?.board ?? null) : null),
      stateAt: (step) => (Number.isInteger(step) ? (replayed.states[step] ?? null) : null),
      source: replayed,
    };
  }, [replayed]);

  // Ordinary teaching scenarios can restart a completed position as active.
  // A recording must keep its ending, including one that its moves do not show.
  const canResume = replayed !== null && !replayed.finished;

  const handleLoadIntoSandbox = useCallback(() => {
    if (!replayed || !canResume || !onImportScenario) return;
    const scenario: LoadableScenario = {
      id: `rgn-import-${Date.now()}`,
      name:
        replayed.headers.event ||
        `Imported ${replayed.headers.boardType} (${replayed.headers.numPlayers}p)`,
      description: `Imported from RingRift Game Notation (${replayed.moves.length} moves).`,
      category: 'custom',
      tags: ['notation', 'imported', replayed.headers.boardType],
      boardType: replayed.headers.boardType,
      playerCount: replayed.headers.numPlayers,
      createdAt: new Date().toISOString(),
      source: 'custom',
      keepSeats: true,
      resumeFromNotation: true,
      state: serializeGameState(replayed.finalState),
    };
    setOpen(false);
    reset();
    onImportScenario(scenario);
  }, [canResume, onImportScenario, replayed, reset]);

  const summaryText = useMemo(() => {
    if (!replayed) return '';
    const { boardType, numPlayers } = replayed.headers;
    const winner = replayed.finalState.winner ?? replayed.declaredOutcome;
    const ending =
      winner === 'draw'
        ? 'Finished: a draw'
        : winner != null
          ? `Finished: Player ${winner} won`
          : replayed.finished
            ? 'Finished'
            : 'Still being played';
    return `${boardType} · ${numPlayers} players · ${replayed.moves.length} ${
      replayed.moves.length === 1 ? 'move' : 'moves'
    } · ${ending}`;
  }, [replayed]);

  const ignoredTags = Object.keys(replayed?.headers.extra ?? {});

  return (
    <>
      <button
        type="button"
        data-testid="open-notation-import"
        onClick={() => setOpen(true)}
        className="mt-2 block text-base font-bold text-ink underline underline-offset-4"
      >
        Import notation (.rgn)
      </button>

      {reviewing && replayed ? (
        <GameReviewDialog
          load={reviewLoader}
          onBack={() => setReviewing(false)}
          backLabel="Back to import"
          offline
        />
      ) : (
        <Dialog
          isOpen={open}
          onClose={close}
          labelledBy="notation-import-title"
          initialFocusRef={titleRef}
          className="mx-3 max-h-[90dvh] w-full max-w-lg overflow-auto rounded-2xl bg-ground text-ink shadow-xl"
        >
          <div className="space-y-4 p-4">
            <div className="flex items-center justify-between gap-2">
              <h2
                id="notation-import-title"
                ref={titleRef}
                tabIndex={-1}
                className="text-2xl focus:outline-none"
              >
                Import game notation
              </h2>
              <Button size="sm" variant="secondary" onClick={close}>
                Close
              </Button>
            </div>

            <p className="text-soft">
              Paste a game in RingRift notation or choose an <code>.rgn</code> file. You can review
              every move, and play on if the game is not over.
            </p>

            <div className="flex flex-wrap items-center gap-2">
              <Button
                size="sm"
                variant="secondary"
                onClick={() => {
                  setText(SAMPLE_HEX8_RGN);
                  validateAndPreview(SAMPLE_HEX8_RGN);
                }}
              >
                Load sample Hex8 game
              </Button>
              <label className="relative cursor-pointer has-[:focus-visible]:outline-3 has-[:focus-visible]:outline-offset-3 has-[:focus-visible]:outline-ink rounded-lg border border-slate-600 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800">
                Upload .rgn file
                <input
                  type="file"
                  accept=".rgn,.txt,text/plain"
                  onChange={handleFileUpload}
                  className="sr-only"
                />
              </label>
            </div>

            <textarea
              aria-label="RingRift Game Notation input"
              data-testid="notation-import-input"
              rows={8}
              value={text}
              onChange={(e) => {
                setText(e.target.value);
                reset();
              }}
              placeholder={'[Format "RGN/1"]\n[Board "hex8"]\n[Players "2"]\n\n1. P1:R e5\n...'}
              className="w-full rounded-lg border border-slate-700 bg-slate-900 p-2.5 font-mono text-xs text-slate-100 placeholder:text-slate-500 focus:border-emerald-400 focus:outline-none"
            />

            {error && (
              <p
                role="alert"
                data-testid="notation-import-error"
                className="rounded-lg border border-rose-500/40 bg-rose-950/60 [overflow-wrap:anywhere] px-3 py-2 text-xs text-rose-200"
              >
                {error}
              </p>
            )}

            {replayed && (
              <div
                role="status"
                data-testid="notation-import-preview"
                className="space-y-2 [overflow-wrap:anywhere] rounded-lg border border-emerald-500/40 bg-emerald-950/40 px-3 py-2.5 text-xs text-emerald-100"
              >
                <div className="font-semibold">Every move replays</div>
                <div>{summaryText}</div>
                {replayed.finished && replayed.finalState.gameStatus === 'active' && (
                  <p>
                    The result comes from the file. The moves do not show it, for example because a
                    player resigned or ran out of time.
                  </p>
                )}
                {ignoredTags.length > 0 && (
                  <p data-testid="notation-import-ignored">
                    Not used by RingRift:{' '}
                    {ignoredTags
                      .slice(0, 5)
                      .map((tag) => (tag.length > 40 ? `${tag.slice(0, 40)}…` : tag))
                      .join(', ')}
                    {ignoredTags.length > 5 && ` and ${ignoredTags.length - 5} more`}. Every game
                    starts from the empty board.
                  </p>
                )}
                {onImportScenario && !canResume && (
                  <p>This game is over, so you can review it but not play on.</p>
                )}
              </div>
            )}

            <div className="flex flex-wrap items-center justify-end gap-2">
              <Button
                size="sm"
                variant="secondary"
                onClick={() => validateAndPreview(text)}
                disabled={!text.trim()}
              >
                Validate &amp; Preview
              </Button>
              {replayed && (
                <Button size="sm" variant="secondary" onClick={() => setReviewing(true)}>
                  Review game
                </Button>
              )}
              {canResume && onImportScenario && (
                <Button size="sm" onClick={handleLoadIntoSandbox}>
                  Load into Sandbox
                </Button>
              )}
            </div>
          </div>
        </Dialog>
      )}
    </>
  );
}
