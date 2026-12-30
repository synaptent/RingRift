import React, { useState, useRef } from 'react';
import type { GameState } from '../../shared/types/game';
import type { SerializedGameState } from '../../shared/engine/contracts/serialization';
import { ScenarioLimitError } from '../sandbox/scenarioLoader';
import { describeSavedPosition } from '../sandbox/scenarioMetadata';
import type { LoadableScenario } from '../sandbox/scenarioTypes';
import {
  buildScenario,
  saveCurrentGameState,
  exportScenarioToFile,
} from '../sandbox/statePersistence';
import { PositionDialogNotice, type PositionNotice } from './PositionDialogNotice';
import { captureFocusReturn, Dialog } from './ui/Dialog';
import { InlineAlert } from './ui/InlineAlert';
import { Button } from './ui/Button';

export interface SaveStateDialogProps {
  isOpen: boolean;
  onClose: () => void;
  gameState: GameState | null;
  /** Live updates are independent of the position captured on opening. */
  notice?: PositionNotice | undefined;
  /** The position before the first move, read when the game is saved. */
  getOpening?: (() => SerializedGameState | null) | undefined;
  onSaved?: (scenario: LoadableScenario) => void;
}

export const SaveStateDialog: React.FC<SaveStateDialogProps> = ({ isOpen, ...props }) =>
  isOpen ? <SaveStateForm {...props} /> : null;

function SaveStateForm({
  onClose,
  gameState,
  getOpening,
  notice,
  onSaved,
}: Omit<SaveStateDialogProps, 'isOpen'>) {
  // The host supplies a snapshot per revision. AI turns can continue while
  // the player names a position or makes space to retry a local save.
  // Its opening is read from the same game, even if the board has closed since.
  const [{ position, readOpening }, setKept] = useState({
    position: gameState,
    readOpening: getOpening,
  });
  const [name, setName] = useState('');
  const [description, setDescription] = useState('');
  const [exportToFile, setExportToFile] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // A file download doesn't make room for another position in this browser.
  const [limitMessage, setLimitMessage] = useState<string | null>(null);
  const [fileOption, setFileOption] = useState<'available' | 'requested' | null>(null);
  const nameInputRef = useRef<HTMLInputElement | null>(null);

  const [pendingExport, setPendingExport] = useState<LoadableScenario | null>(null);
  const formRef = useRef<HTMLFormElement>(null);
  const retryRef = useRef<HTMLButtonElement>(null);
  const returnFocus = useRef<ReturnType<typeof captureFocusReturn>>(null);

  React.useLayoutEffect(() => {
    const restore = returnFocus.current;
    returnFocus.current = null;
    if (pendingExport && retryRef.current) restore?.(retryRef.current);
  }, [pendingExport]);

  if (!pendingExport && gameState && gameState.id !== position?.id) {
    setKept({ position: gameState, readOpening: getOpening });
    setError(null);
    setLimitMessage(null);
    setFileOption(null);
    if (position) {
      setName('');
      setDescription('');
      setExportToFile(false);
    }
  }

  const handleSave = (fileOnly = false) => {
    let scenario = pendingExport;
    if (!scenario) {
      if (!position) {
        setError('No game state available to save');
        return;
      }
      if (!name.trim()) {
        setError('Please enter a name for the saved state');
        return;
      }

      setSaving(true);
      setError(null);
      if (!fileOnly) setLimitMessage(null);
      try {
        const metadata = {
          name: name.trim(),
          description: description.trim() || undefined,
          opening: readOpening?.(),
        };
        if (fileOnly) {
          // Keep the selected snapshot available until the player can check the download.
          exportScenarioToFile(buildScenario(position, metadata));
          setFileOption('requested');
          setExportToFile(false);
          return;
        }
        scenario = saveCurrentGameState(position, metadata);
        setFileOption(null);
      } catch (err) {
        setFileOption('available');
        if (!fileOnly && err instanceof ScenarioLimitError) {
          setLimitMessage(err.message);
          return;
        }
        setError(
          fileOnly
            ? 'JSON download failed. Try again or save in this browser.'
            : (err instanceof Error && err.message) || 'Failed to save game state'
        );
        return;
      } finally {
        setSaving(false);
      }
      onSaved?.(scenario);
    }

    if (exportToFile) {
      try {
        exportScenarioToFile(scenario);
      } catch {
        // Saving generated a new ID. Only retry the download of that exact snapshot.
        if (!pendingExport) returnFocus.current = captureFocusReturn(formRef.current);
        setPendingExport(scenario);
        setError(
          'Game state saved locally. JSON export failed. Retry the export or close this dialog.'
        );
        return;
      }
    }
    onClose();
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    handleSave();
  };

  return (
    <Dialog
      isOpen
      onClose={onClose}
      labelledBy="save-state-title"
      describedBy={notice ? 'save-live-status' : undefined}
      initialFocusRef={nameInputRef}
      closeOnBackdropClick={false}
      className="bg-slate-900 rounded-2xl border border-slate-700 w-full max-w-md max-h-[90dvh] overflow-y-auto p-6 shadow-2xl"
    >
      <h2 id="save-state-title" className="text-xl font-bold text-ink mb-4">
        Save Game State
      </h2>
      {notice && (
        <div className="mb-3">
          <PositionDialogNotice id="save-live-status" notice={notice} />
        </div>
      )}
      {position && !pendingExport && (
        <p className="mb-4 text-sm text-slate-300">
          <span className="block font-medium">{describeSavedPosition(position)}</span>
          This saves the game as it was when you opened this window.
        </p>
      )}

      <form
        ref={formRef}
        onSubmit={handleSubmit}
        onKeyDown={(event) => {
          // A held Enter can activate Retry export as soon as Save changes. Keep notes multiline.
          if (
            event.key === 'Enter' &&
            event.repeat &&
            !event.nativeEvent.isComposing &&
            (event.target instanceof HTMLInputElement ||
              event.target instanceof HTMLButtonElement ||
              event.target instanceof HTMLAnchorElement)
          ) {
            event.preventDefault();
          }
        }}
        onChange={() => {
          if (fileOption === 'requested') setFileOption('available');
        }}
        className="space-y-4"
      >
        <div>
          <label htmlFor="save-name" className="block text-sm text-slate-400 mb-1">
            Name <span className="text-red-400">*</span>
          </label>
          <input
            ref={nameInputRef}
            id="save-name"
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="My saved game"
            className="w-full px-3 py-2 rounded-lg bg-slate-800 border border-slate-600 text-ink placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent"
            disabled={saving || !!pendingExport}
          />
        </div>

        <div>
          <label htmlFor="save-description" className="block text-sm text-slate-400 mb-1">
            Description (optional)
          </label>
          <textarea
            id="save-description"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
            placeholder="Describe this game state..."
            rows={3}
            className="w-full px-3 py-2 rounded-lg bg-slate-800 border border-slate-600 text-ink placeholder-slate-400 resize-none focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent"
            disabled={saving || !!pendingExport}
          />
        </div>

        <label className="flex items-center gap-2 text-sm text-slate-300 cursor-pointer">
          <input
            type="checkbox"
            checked={exportToFile}
            onChange={(e) => setExportToFile(e.target.checked)}
            className="rounded border-slate-600 bg-slate-800 text-emerald-500 focus:ring-emerald-500 focus:ring-offset-0"
            disabled={saving || !!pendingExport}
          />
          Also export as JSON file
        </label>

        {(error || limitMessage) && (
          <InlineAlert variant="error">
            {error && <p>{error}</p>}
            {limitMessage && (
              <>
                <p>
                  {limitMessage}
                  {fileOption !== 'requested' && ' For a file copy, choose Download JSON only.'}
                </p>
                <p className="mt-2">
                  <a
                    className="font-semibold underline"
                    href="/sandbox"
                    target="_blank"
                    rel="noopener noreferrer"
                  >
                    Open setup in a new tab
                  </a>{' '}
                  to make space. Under More options, turn on “Show analysis tools during the game”.
                  Choose Browse saved positions → My Scenarios.
                </p>
                <p className="mt-2">
                  Export the old position and check the file before deleting it. Then return here
                  and press Save.
                </p>
              </>
            )}
          </InlineAlert>
        )}
        {fileOption === 'requested' && (
          <InlineAlert variant="info">
            Check your downloads for the JSON file before closing. This position is still unsaved in
            the browser.
          </InlineAlert>
        )}
        {fileOption && (
          <Button
            type="button"
            variant="secondary"
            disabled={saving || !name.trim()}
            onClick={() => handleSave(true)}
          >
            Download JSON only
          </Button>
        )}

        <div className="flex justify-end gap-3 pt-2">
          <Button type="button" variant="secondary" onClick={onClose} disabled={saving}>
            {pendingExport ? 'Close' : 'Cancel'}
          </Button>
          <Button ref={retryRef} type="submit" disabled={saving || !name.trim()}>
            {pendingExport ? 'Retry export' : saving ? 'Saving...' : 'Save'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

export default SaveStateDialog;
