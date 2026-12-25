/**
 * @fileoverview Sandbox AI Diagnostics - UTILITY, NOT CANONICAL
 *
 * SSoT alignment: This module provides **diagnostics utilities** for sandbox AI.
 * It contains no rules logic.
 *
 * This utility:
 * - Records AI decision metadata to window global for debugging
 * - Provides getSandboxAiDiagnostics() for diagnostic UIs
 * - Used by sandboxAI.ts for decision source tracking
 *
 * DO NOT add rules logic here - this is a pure utility module.
 *
 * @see docs/architecture/FSM_MIGRATION_STATUS_2025_12.md
 * @see docs/rules/SSOT_BANNER_GUIDE.md
 */

import type { GameState } from '../../shared/types/game';
import { describeAiFallback } from '../../shared/utils/aiFallbackText';

export type SandboxAiDecisionSource = 'service' | 'local' | 'unavailable' | 'mismatch';

export interface SandboxAiDiagnosticEntry {
  timestamp: number;
  gameId: string;
  boardType: GameState['boardType'];
  numPlayers: number;
  playerNumber: number;
  requestedDifficulty: number;
  source: SandboxAiDecisionSource;
  aiType?: string;
  difficulty?: number;
  heuristicProfileId?: string | null;
  useNeuralNet?: boolean | null;
  nnModelId?: string | null;
  nnCheckpoint?: string | null;
  nnueCheckpoint?: string | null;
  modelId?: string | null;
  evalMode?: string | null;
  simulationBudget?: number | null;
  device?: string | null;
  searchStatsSummary?: Record<string, unknown> | null;
  thinkingTimeMs?: number | null;
  /**
   * Set when the service answered but not with the engine this level is
   * meant to use (e.g. its neural network could not be loaded).
   */
  fallbackReason?: string | null;
  error?: string;
}

type SandboxAiDiagnosticStore = Record<number, SandboxAiDiagnosticEntry>;

declare global {
  interface Window {
    __RINGRIFT_SANDBOX_AI_META__?: SandboxAiDiagnosticStore;
  }
}

/** A new engine owns a fresh store, even when reloading the same scenario ID. */
export function resetSandboxAiDiagnostics(): void {
  if (typeof window !== 'undefined') window.__RINGRIFT_SANDBOX_AI_META__ = {};
}

/** Capture before awaiting a move. Some scenarios have no opponent cancellation signal. */
export function captureSandboxAiRecorder(): (entry: SandboxAiDiagnosticEntry) => void {
  const store =
    typeof window === 'undefined' ? undefined : (window.__RINGRIFT_SANDBOX_AI_META__ ??= {});
  return (entry) => {
    if (store && store === window.__RINGRIFT_SANDBOX_AI_META__) {
      store[entry.playerNumber] = entry;
    }
  };
}

export function recordSandboxAiDiagnostics(entry: SandboxAiDiagnosticEntry): void {
  captureSandboxAiRecorder()(entry);
}

export function getSandboxAiDiagnostics(): SandboxAiDiagnosticStore {
  if (typeof window === 'undefined') {
    return {};
  }
  return window.__RINGRIFT_SANDBOX_AI_META__ ?? {};
}

/**
 * Player-facing description of a service-side engine downgrade, or null when
 * the move was served by the engine the level is meant to use.
 */
export function describeSandboxAiFallback(entry: SandboxAiDiagnosticEntry): string | null {
  if (entry.source !== 'service' || !entry.fallbackReason) {
    return null;
  }
  return describeAiFallback(entry.requestedDifficulty, entry.fallbackReason);
}
