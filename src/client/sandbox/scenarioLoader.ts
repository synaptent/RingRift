/**
 * @fileoverview Scenario Loading Utilities - UTILITY, NOT CANONICAL
 *
 * SSoT alignment: This module provides **scenario loading utilities** for sandbox.
 * It contains no rules logic.
 *
 * This utility:
 * - Loads scenarios from contract test vectors
 * - Loads curated learning scenarios
 * - Loads/saves custom scenarios from localStorage
 * - Filters scenarios by category, board type, and search query
 *
 * DO NOT add rules logic here - this is a pure utility module.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import type {
  LoadableScenario,
  ScenarioCategory,
  VectorBundle,
  ContractTestVector,
  CuratedScenarioBundle,
} from './scenarioTypes';
import { CUSTOM_SCENARIOS_STORAGE_KEY, MAX_CUSTOM_SCENARIOS } from './scenarioTypes';
import { scenarioDisplayMetadata } from './scenarioMetadata';
import type { BoardType } from '../../shared/types/game';

/**
 * List of vector files to load.
 * These are copied from tests/fixtures/contract-vectors/v2/ to public/scenarios/vectors/
 * at build time.
 */
const VECTOR_FILES = [
  'placement.vectors.json',
  'movement.vectors.json',
  'capture.vectors.json',
  'chain_capture.vectors.json',
  'line_detection.vectors.json',
  'territory_processing.vectors.json',
  'territory.vectors.json',
];

/**
 * Convert a vector ID to a human-readable name.
 * e.g., "placement.initial.center" -> "Placement: Initial Center"
 */
function formatVectorName(id: string): string {
  const parts = id.split('.');
  if (parts.length === 0) return id;

  return parts
    .map((part, i) => {
      // Capitalize first part, format rest with spaces
      const formatted = part.replace(/_/g, ' ');
      if (i === 0) {
        return formatted.charAt(0).toUpperCase() + formatted.slice(1);
      }
      return formatted;
    })
    .join(': ');
}

/**
 * Convert a contract test vector to a loadable scenario.
 */
export function vectorToScenario(vector: ContractTestVector): LoadableScenario {
  const state = vector.input.state;
  const boardType = state.board.type as BoardType;

  return {
    id: vector.id,
    name: formatVectorName(vector.id),
    description: vector.description,
    category: vector.category as ScenarioCategory,
    tags: vector.tags || [],
    boardType,
    playerCount: state.players.length,
    createdAt: vector.createdAt,
    source: 'vector',
    state,
    suggestedMove: vector.input.move,
  };
}

// Device saves are available while the two remote catalogs load.
// Bound the full response even if the transport ignores cancellation.
const CATALOG_TIMEOUT_MS = 8_000;

export interface ScenarioCatalogRequest {
  signal: AbortSignal;
  bundles: Map<string, LoadableScenario[]>;
}

async function readCatalog<T>(url: string, owner?: AbortSignal): Promise<T> {
  const controller = new AbortController();
  const abort = () => controller.abort();
  const interrupted = new Promise<never>((_, reject) => {
    controller.signal.addEventListener(
      'abort',
      () => {
        reject(
          new Error(owner?.aborted ? 'Scenario picker closed.' : 'Scenario download timed out.')
        );
      },
      { once: true }
    );
  });
  const timer = setTimeout(abort, CATALOG_TIMEOUT_MS);
  owner?.addEventListener('abort', abort, { once: true });
  try {
    const download = fetch(url, { signal: controller.signal }).then((response) => {
      if (controller.signal.aborted) throw new Error('Scenario download cancelled.');
      if (!response.ok) throw new Error(`Scenario download failed (${response.status}).`);
      return response.json() as Promise<T>;
    });
    void download.catch(() => undefined);
    return await Promise.race([download, interrupted]);
  } finally {
    owner?.removeEventListener('abort', abort);
    clearTimeout(timer);
  }
}

/**
 * Load scenario bundles from vector files.
 * Fetches from /scenarios/vectors/ directory.
 *
 * Pass a copy of this picker's last successful files to retry a partial download.
 * Other callers always start with an empty catalog.
 */
export async function loadVectorScenarios(
  onIssue?: () => void,
  request?: ScenarioCatalogRequest
): Promise<LoadableScenario[]> {
  if (request?.signal.aborted) return [];
  const bundles = request?.bundles ?? new Map<string, LoadableScenario[]>();
  // Start the fixed set together so delays do not add up. Settled results
  // are in catalog order even if a later file arrives first.
  const files = await Promise.allSettled(
    VECTOR_FILES.map((filename) =>
      readCatalog<VectorBundle>(`/scenarios/vectors/${filename}`, request?.signal)
    )
  );
  if (request?.signal.aborted) return [];
  for (const [index, file] of files.entries()) {
    const filename = VECTOR_FILES[index];
    if (file.status === 'rejected') {
      onIssue?.();
      console.warn(`Failed to load vector file: ${filename}`, file.reason);
      continue;
    }
    const bundle = file.value;
    if (!Array.isArray(bundle?.vectors)) {
      onIssue?.();
      console.warn(`Missing or invalid vector list in ${filename}`);
      continue;
    }

    const scenarios: LoadableScenario[] = [];
    let skipped = 0;
    for (const vector of bundle.vectors) {
      // Check the fields used by conversion, search and rendering here.
      // Position validation still happens when a scenario is selected.
      const state = vector?.input?.state;
      if (
        typeof vector?.id !== 'string' ||
        !vector.id.trim() ||
        typeof state?.board?.type !== 'string' ||
        !Array.isArray(state.players) ||
        typeof vector.description !== 'string' ||
        typeof vector.category !== 'string' ||
        vector.category in Object.prototype ||
        (vector.tags != null &&
          (!Array.isArray(vector.tags) || !vector.tags.every((tag) => typeof tag === 'string')))
      ) {
        skipped++;
        continue;
      }
      scenarios.push(vectorToScenario(vector));
    }
    if (skipped) {
      onIssue?.();
      console.warn(`Skipped ${skipped} invalid vectors in ${filename}`);
      if (!scenarios.length) continue;
    }
    // A valid empty file clears its old cards. IDs may repeat across files.
    bundles.set(filename, scenarios);
  }

  return VECTOR_FILES.flatMap((file) => bundles.get(file) ?? []);
}

/**
 * Load curated learning scenarios.
 * Fetches from /scenarios/curated.json.
 *
 * @returns Array of curated scenarios
 */
export async function loadCuratedScenarios(
  onIssue?: () => void,
  request?: ScenarioCatalogRequest
): Promise<LoadableScenario[]> {
  try {
    if (request?.signal.aborted) return [];
    const bundle = await readCatalog<CuratedScenarioBundle>(
      '/scenarios/curated.json',
      request?.signal
    );
    if (request?.signal.aborted) return [];
    if (!Array.isArray(bundle?.scenarios)) {
      onIssue?.();
      console.warn('Curated scenario list is missing or invalid');
      return [];
    }

    const cards = bundle.scenarios.filter(hasScenarioCard);
    const skipped = bundle.scenarios.length - cards.length;
    if (skipped) {
      onIssue?.();
      console.warn(`Skipped ${skipped} invalid curated scenario cards`);
    }

    return cards.map(({ rulesSnippet, ...scenario }) => {
      const display = scenarioDisplayMetadata(scenario);
      // Shipped cards include extra text categories such as ai_battle.
      // Keep those labels, but never read an inherited category as JSX.
      const category = scenario.category;
      return {
        ...scenario,
        ...display,
        name: typeof scenario.name === 'string' ? scenario.name : scenario.id,
        category:
          typeof category === 'string' && !(category in Object.prototype)
            ? category
            : display.category,
        ...(typeof rulesSnippet === 'string' ? { rulesSnippet } : {}),
      };
    });
  } catch (err) {
    if (request?.signal.aborted) return [];
    onIssue?.();
    console.warn('Failed to load curated scenarios', err);
    return [];
  }
}

// The opaque row has no scenario ID, so it can never be played, counted
// against the position limit or overwritten by a matching card.
type DamagedList = { damagedList: string };
export type DeviceSaveIssue = 'unavailable' | 'partial' | DamagedList;

function isDamagedList(row: unknown): row is DamagedList {
  return (
    typeof row === 'object' &&
    row !== null &&
    'damagedList' in row &&
    typeof row.damagedList === 'string' &&
    Object.keys(row).length === 1
  );
}

// Keep the original row only while the picker holds its display copy.
// Repaired labels can hide differences between two stored positions.
const savedRows = new WeakMap<LoadableScenario, LoadableScenario>();

/**
 * Load custom scenarios from localStorage.
 * Report unreadable saves separately so the picker can still show healthy cards.
 *
 * @returns Array of user-saved scenarios
 */
export function loadCustomScenarios(
  onIssue?: (issue: DeviceSaveIssue) => void
): LoadableScenario[] {
  try {
    // Repair only the picker's copy. An unrelated save must not rewrite a
    // position's original metadata or discard an entry we cannot display.
    const rows = readCustomScenarios('display');
    const cards = rows.filter(hasScenarioCard);
    if (cards.length < rows.length) onIssue?.(rows.find(isDamagedList) ?? 'partial');
    return cards.map((row) => {
      const card = {
        ...row,
        name: typeof row.name === 'string' ? row.name : row.id,
        ...scenarioDisplayMetadata(row),
      };
      savedRows.set(card, row);
      return card;
    });
  } catch (err) {
    console.warn('Failed to load custom scenarios from localStorage', err);
    onIssue?.('unavailable');
    return [];
  }
}

function hasScenarioId(row: unknown): row is { id: string } {
  return typeof row === 'object' && row !== null && 'id' in row && typeof row.id === 'string';
}

// Only screen fields needed for the card. The position itself is validated
// separately when the player chooses it.
function hasScenarioCard(row: unknown): row is LoadableScenario {
  if (!hasScenarioId(row)) return false;
  const card = row as Partial<LoadableScenario>;
  return (
    Array.isArray(card.tags) &&
    typeof card.boardType === 'string' &&
    typeof card.playerCount === 'number' &&
    Number.isFinite(card.playerCount)
  );
}

// Keep the read outside the parse handler. Access failures cannot tell us
// whether a previous list exists and must prevent any write.
function readCustomScenarios(operation: 'display' | 'save' | 'delete'): unknown[] {
  const stored = localStorage.getItem(CUSTOM_SCENARIOS_STORAGE_KEY);
  if (stored === null) return [];

  try {
    const parsed: unknown = JSON.parse(stored);
    if (!Array.isArray(parsed)) throw new Error('Stored scenario list is not an array.');
    return parsed;
  } catch {
    if (operation === 'delete') throw new Error('Cannot delete from an unreadable scenario list.');
    // Preserve the original text in the same write as the new position.
    // A quota failure leaves the old value intact. Browsing never writes.
    console.warn('Failed to parse custom scenarios from localStorage');
    return [{ damagedList: stored }];
  }
}

class ScenarioLimitError extends Error {}
class DuplicateScenarioError extends Error {}

// A picker action names exactly one position. Count even unreadable cards
// before dropping the old row so a shared ID cannot destroy both saves.
function withoutScenario(existing: unknown[], id: string, operation: 'save' | 'delete'): unknown[] {
  const retained = existing.filter((row) => !hasScenarioId(row) || row.id !== id);
  if (existing.length - retained.length > 1) {
    throw new DuplicateScenarioError('More than one saved position has this scenario ID.');
  }
  // Only a new visible position needs a free slot. A replacement must
  // preserve the rest of the list, even for older saves above today's cap.
  if (
    operation === 'save' &&
    !existing.some((row) => hasScenarioCard(row) && row.id === id) &&
    retained.filter(hasScenarioCard).length >= MAX_CUSTOM_SCENARIOS
  ) {
    throw new ScenarioLimitError(
      `The limit is ${MAX_CUSTOM_SCENARIOS} saved positions. Nothing was removed. ` +
        'In Debug mode, open Load Scenario → My Scenarios. Export any position you want to keep, then delete one and try again.'
    );
  }
  return retained;
}

/**
 * Save a custom scenario to localStorage.
 * Replaces a unique matching ID. Ambiguous updates leave storage untouched.
 * Refuses new positions at the limit without evicting older saves.
 *
 * @param scenario - The scenario to save
 */
export function saveCustomScenario(scenario: LoadableScenario): void {
  try {
    const retained = withoutScenario(readCustomScenarios('save'), scenario.id, 'save');
    localStorage.setItem(CUSTOM_SCENARIOS_STORAGE_KEY, JSON.stringify([scenario, ...retained]));
  } catch (err) {
    if (err instanceof ScenarioLimitError) throw err;
    console.error('Failed to save custom scenario to localStorage', err);
    throw new Error('Failed to save scenario. Check browser storage access and available space.');
  }
}

/**
 * Pass the card returned by loadCustomScenarios to check for replacements.
 * Callers passing an ID request removal of its current version.
 */
export function deleteCustomScenario(id: string): boolean;
export function deleteCustomScenario(card: LoadableScenario): boolean | 'changed' | 'duplicate';
export function deleteCustomScenario(
  target: string | LoadableScenario
): boolean | 'changed' | 'duplicate' {
  try {
    const existing = readCustomScenarios('delete');
    const id = typeof target === 'string' ? target : target.id;
    // Check uniqueness before comparing a card to the first match.
    const filtered = withoutScenario(existing, id, 'delete');
    if (typeof target !== 'string') {
      // Ignore unrelated writes. Compare and remove from the same list.
      const original = savedRows.get(target);
      const current = existing.find((row) => hasScenarioId(row) && row.id === id);
      if (!original || JSON.stringify(current) !== JSON.stringify(original)) return 'changed';
    }
    localStorage.setItem(CUSTOM_SCENARIOS_STORAGE_KEY, JSON.stringify(filtered));
    return true;
  } catch (err) {
    if (typeof target !== 'string' && err instanceof DuplicateScenarioError) return 'duplicate';
    console.error('Failed to delete custom scenario from localStorage', err);
    return false;
  }
}

/**
 * Load all scenarios from all sources.
 * Returns scenarios grouped by source type.
 */
export async function loadAllScenarios(): Promise<{
  curated: LoadableScenario[];
  vectors: LoadableScenario[];
  custom: LoadableScenario[];
}> {
  const [curated, vectors] = await Promise.all([loadCuratedScenarios(), loadVectorScenarios()]);

  const custom = loadCustomScenarios();

  return { curated, vectors, custom };
}

/**
 * Filter scenarios by various criteria.
 */
export function filterScenarios(
  scenarios: LoadableScenario[],
  filters: {
    category?: ScenarioCategory | 'all';
    boardType?: BoardType | 'all';
    searchQuery?: string;
  }
): LoadableScenario[] {
  return scenarios.filter((s) => {
    // Category filter
    if (filters.category && filters.category !== 'all' && s.category !== filters.category) {
      return false;
    }

    // Board type filter
    if (filters.boardType && filters.boardType !== 'all' && s.boardType !== filters.boardType) {
      return false;
    }

    // Search query filter
    if (filters.searchQuery) {
      const query = filters.searchQuery.toLowerCase();
      const matchesName = typeof s.name === 'string' && s.name.toLowerCase().includes(query);
      const matchesDescription =
        typeof s.description === 'string' && s.description.toLowerCase().includes(query);
      const matchesTags =
        Array.isArray(s.tags) &&
        s.tags.some((t) => typeof t === 'string' && t.toLowerCase().includes(query));
      if (!matchesName && !matchesDescription && !matchesTags) {
        return false;
      }
    }

    return true;
  });
}
