/**
 * @fileoverview Sandbox State Persistence - UTILITY, NOT CANONICAL
 *
 * SSoT alignment: This module provides **state persistence utilities** for sandbox.
 * It contains no rules logic.
 *
 * This utility:
 * - Saves current game state as custom scenarios
 * - Exports scenarios to downloadable JSON files
 * - Imports scenarios from uploaded JSON files
 * - Builds test fixtures for debugging
 *
 * DO NOT add rules logic here - this is a pure utility module.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import { readStoredMove } from '../../shared/replay/storedMove';
import { getSerializedState } from './sandboxStateManager';
import { scenarioPositionError } from './scenarioValidation';
import { BOARD_CONFIGS } from '../../shared/types/game';
import type {
  GameState,
  BoardType,
  Player,
  TimeControl,
  MoveType,
  Move,
} from '../../shared/types/game';
import type { LoadableScenario, ScenarioCategory } from './scenarioTypes';
import { scenarioDisplayMetadata, scenarioTags } from './scenarioMetadata';
import { type SerializedGameState } from '../../shared/engine/contracts/serialization';
import { computeGlobalLegalActionsSummary, evaluateVictory, isANMState } from '../../shared/engine';
import { saveCustomScenario } from './scenarioLoader';
import { createInitialGameState } from '../../shared/engine/initialState';
import {
  isLegacyMoveType,
  normalizeLegacyMoveType,
} from '../../shared/engine/legacy/legacyMoveTypes';

/**
 * Metadata to include when saving a game state.
 */
export interface SavedGameMetadata {
  /** User-provided name for the saved state */
  name: string;
  /** User-provided description */
  description?: string | undefined;
  /** Optional category override */
  category?: ScenarioCategory | undefined;
  /** Optional tags */
  tags?: string[] | undefined;
  /** The position before the first move, so that the history can be rebuilt. */
  opening?: SerializedGameState | null | undefined;
}

/**
 * Generate a unique ID for a custom scenario.
 */
function generateScenarioId(): string {
  const timestamp = Date.now();
  const random = Math.random().toString(36).substring(2, 9);
  return `custom_${timestamp}_${random}`;
}

/**
 * Infer the category based on game phase.
 */
function inferCategoryFromPhase(phase: string): ScenarioCategory {
  switch (phase) {
    case 'ring_placement':
      return 'placement';
    case 'movement':
      return 'movement';
    case 'chain_capture':
      return 'chain_capture';
    case 'line_processing':
      return 'line_processing';
    case 'territory_processing':
      return 'territory_processing';
    case 'forced_elimination':
      // Forced elimination is a special 7th phase (RR-CANON-R070) that doesn't
      // map to existing scenario categories; treat as custom for now.
      return 'custom';
    default:
      break;
  }

  const maybeMoveType = phase as MoveType;
  const normalized = normalizeLegacyMoveType(maybeMoveType);

  if (normalized === 'process_line' || normalized === 'choose_line_option') {
    return 'line_processing';
  }
  if (normalized === 'choose_territory_option') {
    return 'territory_processing';
  }

  if (isLegacyMoveType(maybeMoveType)) {
    if (maybeMoveType === 'line_formation') {
      return 'line_processing';
    }
    if (maybeMoveType === 'territory_claim') {
      return 'territory_processing';
    }
  }

  return 'custom';
}

/**
 * Save the current game state as a custom scenario.
 *
 * @param gameState - The current game state to save
 * @param metadata - User-provided metadata for the saved state
 * @returns The created LoadableScenario
 */
export function saveCurrentGameState(
  gameState: GameState,
  metadata: SavedGameMetadata
): LoadableScenario {
  const scenario = buildScenario(gameState, metadata);
  saveCustomScenario(scenario);
  return scenario;
}

/** Build the same snapshot for a device save or an independent file download. */
export function buildScenario(gameState: GameState, metadata: SavedGameMetadata): LoadableScenario {
  const serializedState = getSerializedState(gameState);
  const id = generateScenarioId();

  // Match the history scrubber. One turn can record several moves, including automatic steps.
  const index = gameState.moveHistory?.length ?? 0;
  const { currentPlayer, currentPhase, gameStatus } = gameState;
  const over =
    currentPhase === 'game_over' ||
    gameStatus === 'completed' ||
    gameStatus === 'finished' ||
    gameStatus === 'abandoned';
  const phase = currentPhase.charAt(0).toUpperCase() + currentPhase.slice(1).replace(/_/g, ' ');
  const position = over ? 'Game over' : `Player ${currentPlayer} · ${phase}`;
  const defaultDescription = `Move ${index} · ${position}`;

  // Both local saves and downloads should respect the setup chosen on reload.
  const keepSeats =
    gameState.players.length === 2 && gameState.players.every((player) => player.type === 'human');
  const trimmedName = typeof metadata.name === 'string' ? metadata.name.trim() : '';

  return {
    id,
    name: trimmedName || `Saved Game - ${new Date().toLocaleDateString()}`,
    description: metadata.description || defaultDescription,
    category: metadata.category || inferCategoryFromPhase(gameState.currentPhase),
    tags: metadata.tags || ['saved', gameState.currentPhase],
    boardType: gameState.boardType,
    playerCount: gameState.players.length,
    createdAt: new Date().toISOString(),
    source: 'custom',
    state: serializedState,
    ...(keepSeats && { keepSeats }),
    ...(metadata.opening && { opening: metadata.opening }),
  };
}

/**
 * Export a scenario to a downloadable JSON file.
 *
 * @param scenario - The scenario to export
 */
export function exportScenarioToFile(scenario: LoadableScenario): void {
  const json = JSON.stringify(scenario, null, 2);
  const blob = new Blob([json], { type: 'application/json' });

  // Create safe filename
  const safeName =
    scenario.name
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '_')
      .replace(/^_|_$/g, '') || 'scenario';
  const filename = `ringrift_scenario_${safeName}.json`;

  downloadScenarioFile(blob, filename);
}

/** The original text may be truncated or an unknown format. Never import it automatically. */
export function exportDamagedScenarioList(text: string): void {
  downloadScenarioFile(new Blob([text], { type: 'text/plain' }), 'ringrift_damaged_scenarios.txt');
}

function downloadScenarioFile(blob: Blob, filename: string): void {
  const a = document.createElement('a');
  a.download = filename;
  const url = URL.createObjectURL(blob);
  try {
    a.href = url;
    document.body.appendChild(a);
    try {
      a.click();
    } finally {
      document.body.removeChild(a);
    }
  } finally {
    URL.revokeObjectURL(url);
  }
}

/**
 * Export the current game state directly to a file without consuming a local save slot.
 *
 * @param gameState - The game state to export
 * @param name - Name for the exported file
 * @param opening - The position before the first move, if it is known
 */
export function exportGameStateToFile(
  gameState: GameState,
  name: string,
  opening?: SerializedGameState
): void {
  exportScenarioToFile(buildScenario(gameState, { name, opening }));
}

/**
 * Build a lightweight, test-friendly fixture object from a GameState.
 * This is intended for copying into Jest tests so that bugs discovered
 * via the sandbox UI can be reproduced as scripted fixtures.
 */
export function buildTestFixtureFromGameState(gameState: GameState): unknown {
  // Only the diagnostic copy command accepts a position without a history.
  // Ordinary game saves must never silently manufacture an empty prefix.
  const serializedState = getSerializedState(
    gameState.moveHistory === undefined ? { ...gameState, moveHistory: [] } : gameState
  );

  // Global legal-actions summary per player (placements, moves, forced
  // elimination) and ANM state are extremely helpful when debugging
  // early-completion and "no legal moves but game still active" bugs.
  const perPlayerActions = gameState.players.map((p) => ({
    playerNumber: p.playerNumber,
    summary: computeGlobalLegalActionsSummary(gameState, p.playerNumber),
  }));

  const victoryProbe = evaluateVictory(gameState);
  const isActiveNoMoves = isANMState(gameState);

  return {
    kind: 'ringrift_sandbox_fixture_v1',
    boardType: gameState.boardType,
    currentPhase: gameState.currentPhase,
    currentPlayer: gameState.currentPlayer,
    rngSeed: (gameState as GameState & { rngSeed?: number | null }).rngSeed ?? null,
    moveHistory: gameState.moveHistory ?? [],
    historyLength: gameState.history?.length ?? 0,
    debug: {
      gameStatus: gameState.gameStatus,
      perPlayerActions,
      isANMState: isActiveNoMoves,
      victoryProbe,
    },
    state: serializedState,
  };
}

/**
 * Validation result for imported scenarios.
 */
export interface ScenarioValidationResult {
  valid: boolean;
  errors: string[];
  scenario?: LoadableScenario;
  sourceId?: string | undefined;
}

type ImportedFixtureState = Partial<SerializedGameState> & {
  board?: { type?: string };
  currentPhase?: string;
  moveHistory?: Move[];
  players?: Array<{ playerNumber: number }>;
};

interface SandboxFixtureImport {
  kind: 'ringrift_sandbox_fixture_v1';
  state?: ImportedFixtureState;
  boardType?: BoardType;
  moveHistory?: Move[];
  id?: string;
  rngSeed?: number;
  tags?: unknown[];
  name?: string;
  currentPhase?: string;
  description?: string;
}

// Only moves-only fixtures need an inferred two-player starting position.
function createFixtureStart(baseId: string, boardType: BoardType, rngSeed: number | undefined) {
  const timeControl: TimeControl = { type: 'rapid', initialTime: 600, increment: 0 };
  const players: Player[] = [1, 2].map((playerNumber) => ({
    id: `player-${playerNumber}`,
    username: `Player ${playerNumber}`,
    type: 'human',
    playerNumber,
    isReady: true,
    timeRemaining: timeControl.initialTime * 1000,
    ringsInHand: 0,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
  const initialState = createInitialGameState(
    baseId,
    boardType,
    players,
    timeControl,
    false,
    rngSeed
  );
  return getSerializedState({ ...initialState, gameStatus: 'active' });
}

// Validate the stored action shape before saving. Full legality and position
// checks belong to recorded playback.
function fixtureMovesError(moves: unknown, playerCount: number): string | undefined {
  if (!Array.isArray(moves)) return 'Invalid fixture: moveHistory must be an array.';
  for (const [index, move] of moves.entries()) {
    const number = index + 1;
    try {
      readStoredMove(
        { moveNumber: number, moveType: move?.type, moveData: move },
        number,
        playerCount
      );
    } catch {
      return `Invalid fixture action at moveHistory[${index}].`;
    }
  }
  return undefined;
}

/**
 * Validate an imported scenario object.
 */
function validateScenario(data: unknown): ScenarioValidationResult {
  const errors: string[] = [];

  if (!data || typeof data !== 'object') {
    return { valid: false, errors: ['Invalid scenario format: not an object'] };
  }

  const obj = data as Record<string, unknown>;

  // Support importing sandbox test fixtures (`ringrift_sandbox_fixture_v1`)
  // directly as scenarios. These are the objects produced by
  // buildTestFixtureFromGameState and copied via the "Copy test fixture"
  // control in the sandbox UI. A supplied snapshot already includes these
  // actions. Only moves-only fixtures need replay from an inferred start.
  if (obj.kind === 'ringrift_sandbox_fixture_v1') {
    const fixture = obj as unknown as SandboxFixtureImport;
    const fixtureState = fixture.state;
    const serializedState = fixtureState as LoadableScenario['state'] | undefined;

    const boardType = fixture.boardType ?? (fixtureState?.board?.type as BoardType | undefined);
    if (
      typeof boardType !== 'string' ||
      !Object.prototype.hasOwnProperty.call(BOARD_CONFIGS, boardType)
    ) {
      return { valid: false, errors: ['Invalid fixture: missing boardType'] };
    }

    if (serializedState !== undefined) {
      const players = serializedState?.players;
      if (!Array.isArray(players) || players.length < 2 || players.length > 4) {
        return { valid: false, errors: ['Invalid fixture: expected 2 to 4 players'] };
      }
      const problem = scenarioPositionError(serializedState, boardType, players.length);
      if (problem) return { valid: false, errors: [problem] };
    } else if (fixture.moveHistory !== undefined) {
      const problem = fixtureMovesError(fixture.moveHistory, 2);
      if (problem) return { valid: false, errors: [problem] };
    }

    // A snapshot already contains the applied actions. Its outer debug list
    // may be incomplete and is not part of the exported recording.
    const fixtureMoves = serializedState?.moveHistory ?? fixture.moveHistory ?? [];

    const fixtureId = typeof fixture.id === 'string' && fixture.id.trim() ? fixture.id : undefined;
    const baseId = fixtureId ?? 'sandbox_fixture';

    const rngSeed = Number.isSafeInteger(fixture.rngSeed) ? fixture.rngSeed : undefined;
    const stateToUse = serializedState ?? createFixtureStart(baseId, boardType, rngSeed);
    if (stateToUse.rngSeed === undefined && rngSeed !== undefined) {
      stateToUse.rngSeed = rngSeed;
    }

    const tags = scenarioTags(fixture.tags);

    const name =
      typeof fixture.name === 'string' && fixture.name.trim()
        ? (fixture.name as string)
        : 'Sandbox test fixture';

    const currentPhase = fixture.currentPhase || fixtureState?.currentPhase;

    const description =
      typeof fixture.description === 'string' && fixture.description.trim()
        ? (fixture.description as string)
        : `Imported sandbox fixture (phase ${currentPhase ?? 'unknown'})`;

    const scenario: LoadableScenario = {
      id: `imported_${Date.now()}_${baseId}`,
      name,
      description,
      category: 'custom',
      tags: tags.length > 0 ? tags : ['sandbox', 'fixture'],
      boardType,
      playerCount: stateToUse.players.length,
      createdAt: new Date().toISOString(),
      source: 'custom',
      state: stateToUse,
      selfPlayMeta: {
        dbPath: 'sandbox_fixture',
        gameId: baseId,
        totalMoves: fixtureMoves.length,
        ...(serializedState ? {} : { moves: fixtureMoves }),
      },
    };

    return {
      valid: true,
      errors: [],
      scenario,
      sourceId: fixtureId ? `fixture:${fixtureId.trim()}` : undefined,
    };
  }

  // Required fields
  if (typeof obj.id !== 'string' || !obj.id.trim()) {
    errors.push('Missing or invalid "id" field');
  }
  if (typeof obj.name !== 'string' || !obj.name.trim()) {
    errors.push('Missing or invalid "name" field');
  }
  if (!obj.state || typeof obj.state !== 'object') {
    errors.push('Missing or invalid "state" field');
  }
  if (!obj.boardType || typeof obj.boardType !== 'string') {
    errors.push('Missing or invalid "boardType" field');
  }

  // Validate state structure
  if (obj.state && typeof obj.state === 'object') {
    const state = obj.state as Record<string, unknown>;
    if (!state.board || typeof state.board !== 'object') {
      errors.push('Invalid state: missing "board" field');
    }
    if (!state.players || !Array.isArray(state.players)) {
      errors.push('Invalid state: missing "players" array');
    }
    if (typeof state.currentPlayer !== 'number') {
      errors.push('Invalid state: missing "currentPlayer" field');
    }
    if (!state.currentPhase || typeof state.currentPhase !== 'string') {
      errors.push('Invalid state: missing "currentPhase" field');
    }
  }

  if (errors.length > 0) {
    return { valid: false, errors };
  }

  const state = obj.state as LoadableScenario['state'];
  const playerCount = obj.playerCount === undefined ? state.players.length : obj.playerCount;
  if (typeof playerCount !== 'number') return { valid: false, errors: ['Invalid player count'] };
  const problem = scenarioPositionError(state, obj.boardType as BoardType, playerCount);
  if (problem) return { valid: false, errors: [problem] };

  // Construct validated scenario
  const sourceId = String(obj.id).trim();
  const scenario: LoadableScenario = {
    id: `imported_${Date.now()}_${sourceId}`,
    name: String(obj.name).trim(),
    ...scenarioDisplayMetadata(obj),
    boardType: obj.boardType as BoardType,
    playerCount,
    createdAt: new Date().toISOString(),
    source: 'custom',
    state: obj.state as LoadableScenario['state'],
  };
  // Keep the local setup choice, never a list of seats supplied by the file.
  if (obj.keepSeats === true && playerCount === 2 && obj.selfPlayMeta === undefined) {
    scenario.keepSeats = true;
  }
  // The history needs the opening, the position does not. Leave out one that cannot be used.
  if (obj.opening && !scenarioPositionError(obj.opening, scenario.boardType, playerCount)) {
    const opening = obj.opening as SerializedGameState;
    if (opening.moveHistory.length === 0) scenario.opening = opening;
  }

  // Downloading an imported fixture writes a LoadableScenario. Its moves
  // live alongside the starting position, not in that position's history.
  if (obj.selfPlayMeta !== undefined) {
    const meta = obj.selfPlayMeta as Partial<NonNullable<LoadableScenario['selfPlayMeta']>> | null;
    if (
      meta?.dbPath !== 'sandbox_fixture' ||
      typeof meta.gameId !== 'string' ||
      !meta.gameId.trim() ||
      meta.rows !== undefined ||
      meta.completed !== undefined ||
      meta.winner !== undefined
    ) {
      return { valid: false, errors: ['Invalid or unsupported recording metadata.'] };
    }
    const { gameId, totalMoves, moves } = meta;
    if (moves !== undefined) {
      const problem = fixtureMovesError(moves, playerCount);
      if (problem) return { valid: false, errors: [problem] };
    }
    // A snapshot already includes its prefix. Do not replay it again.
    if (
      totalMoves !== (moves ?? state.moveHistory).length ||
      (moves !== undefined && state.moveHistory.length > 0)
    ) {
      return { valid: false, errors: ['Recording length does not match the scenario.'] };
    }
    scenario.selfPlayMeta = {
      dbPath: 'sandbox_fixture',
      gameId,
      totalMoves,
      ...(moves === undefined ? {} : { moves }),
    };
  }
  return { valid: true, errors: [], scenario, sourceId: `scenario:${sourceId}` };
}

/**
 * Match revisions by the ID in the file. Keep this separate from the new
 * ID assigned on import so a preview can never overwrite a device save.
 */
export async function readScenarioPreview(file: File): Promise<{
  scenario: LoadableScenario;
  sourceId: string | undefined;
}> {
  const text = await file.text();

  let data: unknown;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error('Invalid JSON file');
  }

  const result = validateScenario(data);
  if (!result.valid || !result.scenario) {
    throw new Error(`Invalid scenario file:\n${result.errors.join('\n')}`);
  }

  return { scenario: result.scenario, sourceId: result.sourceId };
}

/** Import a validated position with its freshly assigned ID. */
export async function importScenarioFromFile(file: File): Promise<LoadableScenario> {
  return (await readScenarioPreview(file)).scenario;
}

/**
 * Import a scenario from a JSON file and save it to localStorage.
 *
 * @param file - The uploaded File object
 * @returns Promise resolving to the saved scenario
 */
export async function importAndSaveScenarioFromFile(file: File): Promise<LoadableScenario> {
  const scenario = await importScenarioFromFile(file);
  saveCustomScenario(scenario);
  return scenario;
}
