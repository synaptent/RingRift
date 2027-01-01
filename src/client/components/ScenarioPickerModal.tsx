import React, { useState, useEffect, useRef, useCallback } from 'react';
import { CLASSIC_POSITION_NOTE, usesClassicRules } from '../sandbox/scenarioRules';
import { createPortal } from 'react-dom';
import { preventRepeatedChoice } from '../hooks/useChoiceRevision';
import type { LoadableScenario, ScenarioCategory } from '../sandbox/scenarioTypes';
import { CATEGORY_LABELS, DIFFICULTY_LABELS } from '../sandbox/scenarioTypes';
import { scenarioPositionError } from '../sandbox/scenarioValidation';
import {
  type DeviceSaveIssue,
  type ScenarioCatalogRequest,
  loadVectorScenarios,
  loadCuratedScenarios,
  loadCustomScenarios,
  deleteCustomScenario,
  filterScenarios,
} from '../sandbox/scenarioLoader';
import {
  readScenarioPreview,
  exportScenarioToFile,
  exportDamagedScenarioList,
} from '../sandbox/statePersistence';
import { PositionDialogNotice, type PositionNotice } from './PositionDialogNotice';
import { captureFocusReturn, Dialog } from './ui/Dialog';
import { StatusBanner } from './ui/StatusBanner';
import { Button } from './ui/Button';

type TabType = 'curated' | 'vectors' | 'custom';
const CATALOG_ERROR = 'Failed to load scenarios';

// Retry only this catalog. A new picker session retires all its old
// requests, including retries, without tying the two downloads together.
function useScenarioCatalog(
  isOpen: boolean,
  load: (onIssue: () => void, request: ScenarioCatalogRequest) => Promise<LoadableScenario[]>,
  onError: (message: string) => void
) {
  const [result, setResult] = useState<{
    rows: LoadableScenario[];
    bundles: Map<string, LoadableScenario[]>;
    incomplete: boolean;
    retrying?: boolean;
  } | null>(null);
  useEffect(() => {
    if (!isOpen) {
      setResult(null);
      return;
    }
    if (result && !result.retrying) return;
    const controller = new AbortController();
    const download = async () => {
      let incomplete = false;
      try {
        // Only publish files from this attempt if the picker is still open.
        const bundles = new Map(result?.bundles);
        const rows = await load(
          () => {
            incomplete = true;
          },
          { signal: controller.signal, bundles }
        );
        if (controller.signal.aborted) return;
        // Learning is one file. Test scenarios already recover per file, even
        // when one bundle was emptied and another is still offline.
        const unavailable = incomplete && !bundles.size && !rows.length;
        setResult({ rows: unavailable && result ? result.rows : rows, bundles, incomplete });
      } catch (err) {
        if (controller.signal.aborted) return;
        onError(CATALOG_ERROR);
        if (process.env.NODE_ENV !== 'test') {
          console.error('Failed to load scenarios:', err);
        }
        setResult({
          rows: result?.rows ?? [],
          bundles: result?.bundles ?? new Map(),
          incomplete: true,
        });
      }
    };
    void download();
    return () => controller.abort();
  }, [isOpen, load, onError, result]);

  return {
    rows: result?.rows ?? null,
    incomplete: result?.incomplete,
    retrying: result?.retrying,
    retry: () => {
      if (result) setResult({ ...result, retrying: true });
    },
  };
}

type RecordingRef = React.RefObject<{
  scenario: LoadableScenario;
  request: AbortController;
} | null>;

function cancelRecording(pending: RecordingRef) {
  const previous = pending.current;
  pending.current = null;
  previous?.request.abort();
}

interface ImportedPreview {
  id: string | number;
  sequence: number;
  scenario: LoadableScenario | null;
}

export interface ScenarioPickerModalProps {
  isOpen: boolean;
  notice?: PositionNotice | undefined;
  onClose: () => void;
  /** Keep recorded files available until the host accepts the full replay. */
  onSelectScenario: (
    scenario: LoadableScenario,
    signal?: AbortSignal
  ) => void | Promise<void | { error: string }>;
  /**
   * When true, surfaces advanced scenario-management affordances
   * (import/export/delete, RulesMatrix tags, etc.). Defaults to
   * false so the default sandbox UX remains player-first.
   */
  developerToolsEnabled?: boolean;
}

export const ScenarioPickerModal: React.FC<ScenarioPickerModalProps> = ({
  isOpen,
  onClose,
  onSelectScenario,
  notice,
  developerToolsEnabled = false,
}) => {
  const [activeTab, setActiveTab] = useState<TabType>('curated');
  const [custom, setCustom] = useState<LoadableScenario[]>([]);
  // Imported files belong to this picker session, even when their IDs
  // overlap a saved position. Only device saves can write through Delete.
  const [imports, setImports] = useState<ImportedPreview[]>([]);
  const previews = imports.flatMap(({ scenario }) => (scenario ? [scenario] : []));
  const [deleteConflict, setDeleteConflict] = useState<{
    scenario: LoadableScenario;
    reason: 'changed' | 'duplicate';
  } | null>(null);
  const warningRef = useRef<HTMLDivElement>(null);
  // The confirmation returns focus to Delete. Reveal the result next to
  // that control without stealing focus or scrolling again on clock ticks.
  useEffect(() => {
    if (deleteConflict) warningRef.current?.scrollIntoView?.({ block: 'nearest' });
  }, [deleteConflict]);

  const [deviceIssue, setDeviceIssue] = useState<DeviceSaveIssue | null>(null);
  const [downloadFailed, setDownloadFailed] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const importSequence = useRef(0);
  const pending: RecordingRef = useRef(null);
  const [searchQuery, setSearchQuery] = useState('');
  const [categoryFilter, setCategoryFilter] = useState<ScenarioCategory | 'all'>('all');
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const searchInputRef = useRef<HTMLInputElement | null>(null);
  const returnToSearch = useRef<ReturnType<typeof captureFocusReturn>>(null);

  const readDeviceSaves = useCallback(() => {
    setDeleteConflict(null);
    setDeviceIssue(null);
    setDownloadFailed(false);
    return loadCustomScenarios(setDeviceIssue);
  }, []);

  const retryDeviceSaves = (event: React.MouseEvent<HTMLButtonElement>) => {
    returnToSearch.current = captureFocusReturn(event.currentTarget);
    setCustom(readDeviceSaves());
  };

  useEffect(() => {
    if (!isOpen) return;
    setImports([]);
    setImportError(null);
    setError(null);
    setCustom(readDeviceSaves());
  }, [isOpen, readDeviceSaves]);

  const curated = useScenarioCatalog(isOpen, loadCuratedScenarios, setError);
  const vectors = useScenarioCatalog(isOpen, loadVectorScenarios, setError);

  // A retry can fail again and Dismiss can reveal a second error. Only return
  // to search when the focused action actually disappears.
  React.useLayoutEffect(() => {
    const restore = returnToSearch.current;
    returnToSearch.current = null;
    if (searchInputRef.current) restore?.(searchInputRef.current);
  }, [custom, curated.rows, vectors.rows, curated.retrying, vectors.retrying, importError, error]);

  const handleDelete = (scenario: LoadableScenario, trigger: HTMLButtonElement) => {
    if (previews.includes(scenario)) {
      if (document.activeElement === trigger) searchInputRef.current?.focus();
      // Drop the position, but remember which read it superseded until
      // the picker closes. An older read must not bring it back.
      setImports((prev) =>
        prev.map((entry) => (entry.scenario === scenario ? { ...entry, scenario: null } : entry))
      );
      return;
    }
    const result = deleteCustomScenario(scenario);
    if (result === 'changed' || result === 'duplicate') {
      setError(null);
      setDeleteConflict({ scenario, reason: result });
      return;
    }
    if (!result) {
      setDeleteConflict(null);
      setError('Could not delete this scenario. Check browser storage access and try again.');
      return;
    }
    if (deleteConflict?.scenario === scenario) setDeleteConflict(null);
    // The confirmation normally returns to Delete. Only redirect to search
    // when this particular opener is disappearing after a successful write.
    returnToSearch.current = captureFocusReturn(trigger);
    setError(null);
    setCustom((prev) => prev.filter((s) => s !== scenario));
  };

  const handleExport = useCallback((scenario: LoadableScenario) => {
    exportScenarioToFile(scenario);
  }, []);

  const handleImportClick = useCallback(() => {
    fileInputRef.current?.click();
  }, []);

  const handleFileChange = useCallback(async (event: React.ChangeEvent<HTMLInputElement>) => {
    const input = event.currentTarget;
    const file = input.files?.[0];
    if (!file) return;
    // A chosen file takes precedence even while it is being read. Simply
    // dismissing the file chooser leaves the current selection intact.
    cancelRecording(pending);
    input.value = '';
    const sequence = ++importSequence.current;
    setImportError(null);
    try {
      const { scenario, sourceId } = await readScenarioPreview(file);
      // Leaving the custom tab or closing the picker retires its file input.
      if (fileInputRef.current !== input) return;
      const latest = sequence === importSequence.current;
      if (latest) {
        setSearchQuery('');
        setCategoryFilter('all');
      }
      // Keep the newest successful choice per ID and the last file chosen
      // at the top, regardless of which file finished reading first.
      setImports((prev) => {
        // Fixtures without IDs are independent, even in the same millisecond.
        const id = sourceId ?? sequence;
        if (prev.some((entry) => entry.id === id && entry.sequence > sequence)) return prev;
        return [{ id, sequence, scenario }, ...prev.filter((entry) => entry.id !== id)].sort(
          (a, b) => b.sequence - a.sequence
        );
      });
    } catch (err) {
      if (fileInputRef.current !== input || sequence !== importSequence.current) return;
      setImportError(err instanceof Error ? err.message : 'Failed to import scenario');
    }
  }, []);

  if (!isOpen) return null;

  const cards = { curated: curated.rows, vectors: vectors.rows, custom: [...previews, ...custom] };
  const issues = { curated: curated.incomplete, vectors: vectors.incomplete, custom: deviceIssue };
  const catalog = activeTab === 'custom' ? null : { curated, vectors }[activeTab];
  const currentScenarios = cards[activeTab] ?? [];
  const unavailable = issues[activeTab] && currentScenarios.length === 0;
  // Two saves or catalog rows can share an ID. Number them before filtering
  // so hiding one never reuses its buttons or export status for another.
  const previewCards = new Set(previews);
  // Filters and imported files must not renumber two identically named saves.
  const saveNumbers = new Map(custom.map((row, index) => [row, index + 1]));
  const cardKeys = new Map<LoadableScenario, string>();
  const occurrences = new Map<string, number>();
  for (const scenario of currentScenarios) {
    const source = previewCards.has(scenario) ? 'file' : activeTab;
    const id = `${source}-${scenario.id}`;
    const occurrence = occurrences.get(id) ?? 0;
    cardKeys.set(scenario, `${occurrence}-${id}`);
    occurrences.set(id, occurrence + 1);
  }

  const filteredScenarios = filterScenarios(currentScenarios, {
    category: categoryFilter,
    searchQuery,
  });

  const onboardingScenarios =
    activeTab === 'curated' ? filteredScenarios.filter((scenario) => scenario.onboarding) : [];
  const nonOnboardingScenarios =
    activeTab === 'curated'
      ? filteredScenarios.filter((scenario) => !scenario.onboarding)
      : filteredScenarios;

  // Keep the warning by the copy the player can still export. If a filter
  // hides that card, the player must still be able to refresh the list.
  const changedSave = deleteConflict?.scenario;
  const warning = activeTab === 'custom' && deleteConflict && (
    <div ref={warningRef} className="w-full">
      <StatusBanner
        variant="warning"
        role="alert"
        actions={
          <Button type="button" variant="secondary" size="sm" onClick={retryDeviceSaves}>
            Refresh saved positions
          </Button>
        }
      >
        <span className="block truncate font-semibold">{deleteConflict.scenario.name}</span>{' '}
        {deleteConflict.reason === 'duplicate'
          ? 'Two or more saves have the same ID. Nothing was deleted. Export each copy separately.'
          : 'This save changed or was removed. Nothing was deleted. Export this copy before refreshing.'}
      </StatusBanner>
    </div>
  );

  // Alerts and filters can be taller than a landscape phone. Let them
  // scroll with the cards, keeping Close and the running clock in reach.
  const browser = (
    <div
      role="region"
      aria-label="Scenarios and filters"
      tabIndex={0}
      className="min-h-0 overflow-y-auto overscroll-contain [overflow-wrap:anywhere]"
    >
      {/* Tabs */}
      <div className="flex border-b border-slate-700">
        {(['curated', 'vectors', 'custom'] as TabType[]).map((tab) => (
          <button
            key={tab}
            onClick={() => setActiveTab(tab)}
            className={`min-w-0 px-1.5 sm:px-4 py-2 text-sm font-medium [overflow-wrap:anywhere] transition-colors ${
              activeTab === tab
                ? 'text-emerald-400 border-b-2 border-emerald-400'
                : 'text-slate-400 hover:text-ink'
            }`}
          >
            {tab === 'curated'
              ? 'Learning (Rules / FAQ)'
              : tab === 'vectors'
                ? 'Test Scenarios'
                : 'My Scenarios'}
            {cards[tab] !== null && !issues[tab] && (
              <span className="ml-1 text-xs opacity-60">({cards[tab].length})</span>
            )}
          </button>
        ))}
      </div>

      {/* Filters */}
      <div className="p-3 border-b border-slate-700 flex gap-3 flex-wrap">
        <input
          ref={searchInputRef}
          type="text"
          aria-label="Search scenarios"
          placeholder="Search scenarios..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          className="flex-1 min-w-[200px] px-3 py-1.5 rounded-lg bg-slate-800 border border-slate-600 text-sm text-ink placeholder-slate-400 focus:outline-none focus:ring-2 focus:ring-emerald-500 focus:border-transparent"
        />
        <select
          aria-label="Filter by category"
          value={categoryFilter}
          onChange={(e) => setCategoryFilter(e.target.value as ScenarioCategory | 'all')}
          className="px-3 py-1.5 rounded-lg bg-slate-800 border border-slate-600 text-sm text-ink focus:outline-none focus:ring-2 focus:ring-emerald-500"
        >
          <option value="all">All Categories</option>
          {Object.entries(CATEGORY_LABELS).map(([key, label]) => (
            <option key={key} value={key}>
              {label}
            </option>
          ))}
        </select>
        {activeTab === 'custom' && developerToolsEnabled && (
          <>
            <button
              type="button"
              onClick={handleImportClick}
              className="px-3 py-1.5 rounded-lg bg-slate-700 border border-slate-600 text-sm text-ink hover:bg-slate-600 transition-colors"
            >
              Import JSON
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept=".json"
              onChange={handleFileChange}
              className="hidden"
              aria-hidden="true"
            />
          </>
        )}
      </div>

      {/* Error Message */}
      {(importError || error) && (
        <div className="mx-4 mt-3">
          <StatusBanner
            variant="error"
            title="Error"
            actions={
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={(event) => {
                  returnToSearch.current = captureFocusReturn(event.currentTarget);
                  if (importError) setImportError(null);
                  else setError(null);
                }}
              >
                Dismiss
              </Button>
            }
          >
            {importError || error}
          </StatusBanner>
        </div>
      )}

      {changedSave && !filteredScenarios.includes(changedSave) && warning}

      {/* Scenario List */}
      <div className="p-4">
        {activeTab === 'custom' && deviceIssue && (
          <StatusBanner
            className="mb-3"
            variant="warning"
            role="alert"
            actions={
              <Button type="button" variant="secondary" size="sm" onClick={retryDeviceSaves}>
                Retry device saves
              </Button>
            }
          >
            {typeof deviceIssue === 'object' ? (
              <>
                <p>Could not read a saved list. The original text is still on this device.</p>
                {developerToolsEnabled ? (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    onClick={() => {
                      try {
                        exportDamagedScenarioList(deviceIssue.damagedList);
                        setDownloadFailed(false);
                      } catch {
                        setDownloadFailed(true);
                      }
                    }}
                  >
                    Download damaged list
                  </Button>
                ) : (
                  <p>Turn on developer tools to download a copy.</p>
                )}
                {downloadFailed && <p>Could not download the damaged list. Try again.</p>}
              </>
            ) : deviceIssue === 'partial' ? (
              'Could not read some saved scenarios on this device. They are still in storage.'
            ) : (
              'Could not read saved scenarios on this device. Check browser storage access before saving again.'
            )}
          </StatusBanner>
        )}

        {catalog?.incomplete && (
          <StatusBanner
            className="mb-3"
            variant="warning"
            role="alert"
            actions={
              <Button
                type="button"
                variant="secondary"
                size="sm"
                disabled={catalog.retrying}
                onClick={(event) => {
                  returnToSearch.current = captureFocusReturn(event.currentTarget);
                  if (error === CATALOG_ERROR) setError(null);
                  catalog.retry();
                }}
              >
                {catalog.retrying ? 'Retrying...' : 'Retry download'}
              </Button>
            }
          >
            {currentScenarios.length > 0
              ? 'Some scenarios are unavailable. You can still use the downloaded positions.'
              : 'Could not load these scenarios. Try downloading them again.'}
          </StatusBanner>
        )}

        {cards[activeTab] === null ? (
          <div className="text-center text-slate-400 py-8">Loading scenarios...</div>
        ) : unavailable ? null : filteredScenarios.length === 0 ? (
          <div className="text-center text-slate-400 py-8">
            {currentScenarios.length > 0
              ? 'No scenarios match your filters.'
              : activeTab === 'custom'
                ? 'No saved scenarios yet. Save a game state or import a JSON file to see it here.'
                : activeTab === 'curated'
                  ? 'No curated scenarios available yet.'
                  : 'No scenarios match your filters.'}
          </div>
        ) : (
          <div className="space-y-4">
            {activeTab === 'curated' && onboardingScenarios.length > 0 && (
              <section className="space-y-2">
                <div className="flex items-center justify-between">
                  <div>
                    <p className="text-xs uppercase tracking-wide text-emerald-400">Onboarding</p>
                    <p className="text-xs text-slate-400">
                      Recommended rules and FAQ scenarios for first-time players.
                    </p>
                  </div>
                </div>
                <div className="grid grid-cols-1 gap-3">
                  {onboardingScenarios.map((scenario) => (
                    <ScenarioCard
                      key={cardKeys.get(scenario)}
                      scenario={scenario}
                      onSelect={onSelectScenario}
                      pending={pending}
                      onClose={onClose}
                      developerToolsEnabled={developerToolsEnabled}
                      showRulesSnippet={!!scenario.rulesSnippet}
                    />
                  ))}
                </div>
              </section>
            )}

            <div className="grid grid-cols-1 gap-3">
              {nonOnboardingScenarios.map((scenario) => (
                <ScenarioCard
                  key={cardKeys.get(scenario)}
                  deleteWarning={scenario === changedSave ? warning : null}
                  temporary={previewCards.has(scenario)}
                  saveNumber={activeTab === 'custom' ? saveNumbers.get(scenario) : undefined}
                  scenario={scenario}
                  onSelect={onSelectScenario}
                  pending={pending}
                  onClose={onClose}
                  onDelete={
                    activeTab === 'custom' && developerToolsEnabled
                      ? (button) => handleDelete(scenario, button)
                      : undefined
                  }
                  onExport={
                    activeTab === 'custom' && developerToolsEnabled
                      ? () => handleExport(scenario)
                      : undefined
                  }
                  developerToolsEnabled={developerToolsEnabled}
                />
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <Dialog
      isOpen={isOpen}
      onClose={onClose}
      labelledBy="scenario-picker-title"
      describedBy={notice ? 'picker-live-status' : undefined}
      initialFocusRef={searchInputRef}
      onKeyDown={(event) => {
        // Holding Space while tabbing from Keep to Delete can activate Delete on release.
        if (!event.nativeEvent.isComposing && event.target instanceof HTMLButtonElement) {
          preventRepeatedChoice(event);
        }
      }}
      className="bg-slate-900 rounded-2xl border border-slate-700 w-full max-w-3xl max-h-[90dvh] flex flex-col shadow-2xl"
    >
      {/* Header */}
      <div className="shrink-0 p-4 border-b border-slate-700 flex justify-between items-center [overflow-wrap:anywhere]">
        <div>
          <h2 id="scenario-picker-title" className="text-xl font-bold text-ink">
            Load Scenario
          </h2>
          {notice && <PositionDialogNotice id="picker-live-status" notice={notice} />}
        </div>
        <button
          onClick={onClose}
          className="text-slate-400 hover:text-ink transition-colors p-1"
          aria-label="Close"
        >
          <svg className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor">
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M6 18L18 6M6 6l12 12"
            />
          </svg>
        </button>
      </div>

      {browser}
    </Dialog>
  );
};

interface ScenarioCardProps {
  deleteWarning?: React.ReactNode;
  temporary?: boolean;
  saveNumber?: number | undefined;
  scenario: LoadableScenario;
  pending: RecordingRef;
  onSelect: ScenarioPickerModalProps['onSelectScenario'];
  onClose: () => void;
  onDelete?: ((button: HTMLButtonElement) => void) | undefined;
  onExport?: (() => void) | undefined;
  developerToolsEnabled?: boolean;
  /** When true, renders the scenario.rulesSnippet callout if present. */
  showRulesSnippet?: boolean;
}

const ScenarioCard: React.FC<ScenarioCardProps> = ({
  scenario,
  pending,
  onSelect,
  onClose,
  onDelete,
  onExport,
  developerToolsEnabled = false,
  showRulesSnippet = false,
  deleteWarning,
  temporary = false,
  saveNumber,
}) => {
  const questionId = React.useId();
  const deviceSave = !temporary && saveNumber !== undefined;
  const savedAt =
    deviceSave && typeof scenario.createdAt === 'string' ? Date.parse(scenario.createdAt) : NaN;
  const saveLabel = deviceSave
    ? `Device save ${saveNumber}` +
      (Number.isFinite(savedAt) ? ` · ${new Date(savedAt).toLocaleString()}` : '')
    : null;
  const context = `${questionId}-summary ${questionId}-board ${questionId}-players`;
  const [deletion, setDeletion] = useState<{
    scenario: LoadableScenario;
    trigger: HTMLButtonElement;
  } | null>(null);
  const [failedExport, setFailedExport] = useState<LoadableScenario | null>(null);
  const [loadError, setLoadError] = useState<{
    scenario: LoadableScenario;
    message: string;
  } | null>(null);
  // Only the selected card owns the check. Removing a sibling or
  // finishing an older check must leave the new selection alone.
  React.useLayoutEffect(
    () => () => {
      if (pending.current?.scenario === scenario) cancelRecording(pending);
    },
    [pending, scenario]
  );

  const loadRecording = async () => {
    const request = new AbortController();
    pending.current = { scenario, request };
    try {
      const result = await onSelect(scenario, request.signal);
      if (request.signal.aborted) return;
      if (result) setLoadError({ scenario, message: result.error });
      else onClose();
    } catch {
      if (!request.signal.aborted)
        setLoadError({ scenario, message: 'Could not load this recording.' });
    } finally {
      if (pending.current?.request === request) pending.current = null;
    }
  };

  const load = () => {
    if (pending.current?.scenario === scenario) return;
    cancelRecording(pending);
    // Snapshots need position validation even when they carry recording
    // metadata. Full action lists are validated during replay instead.
    if (deviceSave && !scenario.selfPlayMeta?.moves) {
      const { state, boardType, playerCount } = scenario;
      const message = scenarioPositionError(state, boardType, playerCount);
      if (message) {
        setLoadError({ scenario, message });
        return;
      }
    }
    // The host decides whether missing actions mean a valid snapshot or
    // a damaged recording. Keep other file previews until it accepts.
    if (scenario.selfPlayMeta) {
      void loadRecording();
      return;
    }
    // A playable position can require a separate opponent prompt.
    try {
      void onSelect(scenario);
    } finally {
      onClose();
    }
  };

  const exportButton = useRef<HTMLButtonElement>(null);
  const safeTags = Array.isArray(scenario.tags) ? scenario.tags : [];
  const rulesTags = developerToolsEnabled
    ? safeTags.filter((tag) => typeof tag === 'string' && tag.startsWith('Rules_'))
    : [];
  const otherTags = developerToolsEnabled
    ? safeTags.filter((tag) => typeof tag === 'string' && !tag.startsWith('Rules_'))
    : [];
  const categoryLabel = Object.prototype.hasOwnProperty.call(CATEGORY_LABELS, scenario.category)
    ? CATEGORY_LABELS[scenario.category]
    : scenario.category;
  const difficultyLabel =
    scenario.difficulty &&
    Object.prototype.hasOwnProperty.call(DIFFICULTY_LABELS, scenario.difficulty)
      ? DIFFICULTY_LABELS[scenario.difficulty]
      : scenario.difficulty;

  return (
    <div
      role="group"
      aria-labelledby={context}
      className="p-3 rounded-xl border border-slate-700 bg-slate-800/50 flex flex-col sm:flex-row sm:flex-wrap sm:justify-between sm:items-start gap-3 [overflow-wrap:anywhere] hover:border-slate-600 transition-colors"
    >
      <div className="sm:flex-1 min-w-0">
        <div id={`${questionId}-summary`}>
          <h3 className="font-medium text-ink">{scenario.name}</h3>
          {saveLabel && <p className="text-xs text-slate-300">{saveLabel}</p>}
          {temporary && (
            <p className="text-xs text-amber-300">
              Not saved · available until you close this picker
            </p>
          )}
        </div>
        <p className="text-sm text-slate-400 line-clamp-2 mt-1">{scenario.description}</p>
        {loadError?.scenario === scenario && (
          <StatusBanner variant="error">{loadError.message}</StatusBanner>
        )}
        {failedExport === scenario && (
          <StatusBanner
            variant="error"
            actions={
              <Button
                type="button"
                variant="secondary"
                size="sm"
                aria-label="Dismiss export error"
                onClick={(event) => {
                  if (event.currentTarget === document.activeElement) exportButton.current?.focus();
                  setFailedExport(null);
                }}
              >
                Dismiss
              </Button>
            }
          >
            Could not export this scenario. Try Export again.
          </StatusBanner>
        )}
        {showRulesSnippet && scenario.rulesSnippet && (
          <div className="mt-2 px-3 py-2 rounded-lg bg-emerald-900/40 border border-emerald-700/60 text-[11px] text-emerald-100">
            <span className="font-semibold">Rules context:</span>{' '}
            <span>{scenario.rulesSnippet}</span>
          </div>
        )}
        <div className="flex flex-wrap gap-1 mt-2">
          <span className="px-2 py-0.5 text-xs rounded-full bg-slate-700 text-slate-300">
            {categoryLabel}
          </span>
          <span
            id={`${questionId}-board`}
            className="px-2 py-0.5 text-xs rounded-full bg-slate-700 text-slate-300"
          >
            {scenario.boardType}
          </span>
          <span
            id={`${questionId}-players`}
            className="px-2 py-0.5 text-xs rounded-full bg-slate-700 text-slate-300"
          >
            {scenario.playerCount}P
          </span>
          {scenario.state != null && usesClassicRules(scenario.state) && (
            <span
              className="px-2 py-0.5 text-xs rounded-full bg-slate-700 text-slate-300"
              title={CLASSIC_POSITION_NOTE}
            >
              Classic rules
            </span>
          )}
          {scenario.difficulty && (
            <span
              className={`px-2 py-0.5 text-xs rounded-full ${
                scenario.difficulty === 'beginner'
                  ? 'bg-green-900/50 text-green-300'
                  : scenario.difficulty === 'intermediate'
                    ? 'bg-yellow-900/50 text-yellow-300'
                    : 'bg-red-900/50 text-red-300'
              }`}
            >
              {difficultyLabel}
            </span>
          )}
          {developerToolsEnabled && rulesTags.length > 0 && (
            <span className="px-2 py-0.5 text-[10px] rounded-full bg-emerald-900/60 text-emerald-300">
              {rulesTags.length === 1
                ? `RulesMatrix: ${rulesTags[0]}`
                : `RulesMatrix: ${rulesTags.join(', ')}`}
            </span>
          )}
          {developerToolsEnabled && otherTags.length > 0 && (
            <span className="px-2 py-0.5 text-[10px] rounded-full bg-slate-700 text-slate-300">
              Tags: {otherTags.join(', ')}
            </span>
          )}
        </div>
      </div>
      <div className="flex flex-wrap gap-2 sm:shrink-0">
        {onExport && (
          <button
            ref={exportButton}
            aria-describedby={context}
            onClick={(e) => {
              e.stopPropagation();
              try {
                onExport();
                setFailedExport(null);
              } catch {
                setFailedExport(scenario);
              }
            }}
            className="min-h-11 sm:min-h-9 px-2 py-1 text-xs rounded border border-slate-600 text-slate-400 hover:bg-slate-700 hover:text-ink transition-colors"
            title="Export as JSON"
          >
            Export
          </button>
        )}
        {onDelete && (
          <button
            onClick={(e) => {
              e.stopPropagation();
              if (temporary) onDelete(e.currentTarget);
              else setDeletion({ scenario, trigger: e.currentTarget });
            }}
            className="min-h-11 sm:min-h-9 px-2 py-1 text-xs rounded border border-red-600 text-red-400 hover:bg-red-900/30 transition-colors"
            aria-haspopup={temporary ? undefined : 'dialog'}
            title={temporary ? 'Remove imported preview' : 'Delete scenario'}
            aria-describedby={context}
          >
            {temporary ? 'Remove' : 'Delete'}
          </button>
        )}
        <button
          data-game-start=""
          onClick={load}
          aria-describedby={context}
          className="min-h-11 sm:min-h-9 px-3 py-1 text-sm rounded bg-emerald-600 hover:bg-emerald-500 text-white font-medium transition-colors"
        >
          Load
        </button>
      </div>
      {deleteWarning}
      {onDelete &&
        !temporary &&
        deletion?.scenario === scenario &&
        createPortal(
          <Dialog
            isOpen
            role="alertdialog"
            labelledBy={questionId}
            describedBy={`${questionId}-detail`}
            onClose={() => setDeletion(null)}
            className="mx-4 w-full max-w-sm max-h-[85dvh] overflow-y-auto rounded-xl border border-slate-700 bg-slate-900 p-6 shadow-xl"
          >
            <h2 id={questionId} className="text-xl font-bold text-white">
              Delete saved position?
            </h2>
            <p id={`${questionId}-detail`} className="my-4 [overflow-wrap:anywhere] text-slate-200">
              “{scenario.name}” ({saveLabel} · {scenario.boardType} · {scenario.playerCount}P) will
              be removed from this browser. You can’t undo this.
              {failedExport === scenario &&
                ' The last export failed. Keep the position to retry the download.'}
            </p>
            <div className="flex flex-wrap justify-end gap-3">
              <Button variant="secondary" onClick={() => setDeletion(null)}>
                Keep position
              </Button>
              <Button
                variant="danger"
                onClick={() => {
                  setDeletion(null);
                  onDelete(deletion.trigger);
                }}
              >
                Delete position
              </Button>
            </div>
          </Dialog>,
          document.body
        )}
    </div>
  );
};

export default ScenarioPickerModal;
