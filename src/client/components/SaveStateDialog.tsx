import React, { useState, useRef } from 'react';
import type { GameState } from '../../shared/types/game';
import type { SerializedGameState } from '../../shared/engine/contracts/serialization';
import type { LoadableScenario } from '../sandbox/scenarioTypes';
import { saveCurrentGameState, exportScenarioToFile } from '../sandbox/statePersistence';
import { Dialog } from './ui/Dialog';
import { InlineAlert } from './ui/InlineAlert';
import { Button } from './ui/Button';

export interface SaveStateDialogProps {
  isOpen: boolean;
  onClose: () => void;
  gameState: GameState | null;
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
  const nameInputRef = useRef<HTMLInputElement | null>(null);

  const [pendingExport, setPendingExport] = useState<LoadableScenario | null>(null);

  if (!pendingExport && gameState && gameState.id !== position?.id) {
    setKept({ position: gameState, readOpening: getOpening });
    setError(null);
    if (position) {
      setName('');
      setDescription('');
      setExportToFile(false);
    }
  }

  const handleSave = () => {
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
      try {
        scenario = saveCurrentGameState(position, {
          name: name.trim(),
          description: description.trim() || undefined,
          opening: readOpening?.(),
        });
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to save game state');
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
      initialFocusRef={nameInputRef}
      closeOnBackdropClick={false}
      className="bg-slate-900 rounded-2xl border border-slate-700 w-full max-w-md p-6 shadow-2xl"
    >
      <h2 id="save-state-title" className="text-xl font-bold text-ink mb-4">
        Save Game State
      </h2>
      {position && !pendingExport && (
        <p className="mb-4 text-sm text-slate-300">
          This saves the game as it was when you opened this window.
        </p>
      )}

      <form onSubmit={handleSubmit} className="space-y-4">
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

        {error && <InlineAlert variant="error">{error}</InlineAlert>}

        <div className="flex justify-end gap-3 pt-2">
          <Button type="button" variant="secondary" onClick={onClose} disabled={saving}>
            {pendingExport ? 'Close' : 'Cancel'}
          </Button>
          <Button type="submit" disabled={saving || !name.trim()}>
            {pendingExport ? 'Retry export' : saving ? 'Saving...' : 'Save'}
          </Button>
        </div>
      </form>
    </Dialog>
  );
}

export default SaveStateDialog;
