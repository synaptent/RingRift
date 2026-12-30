import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { GameState } from '../../src/shared/types/game';

export function traceFilesIn(dir: string): string[] {
  let names: string[];
  try {
    names = readdirSync(dir);
  } catch (error) {
    if ((error as NodeJS.ErrnoException).code === 'ENOENT') return [];
    throw error;
  }

  // Python's multiplayer-line and recovery suites use contract bundles in
  // this directory. A bundle is not a trace. Keep actual arrays even if a
  // historical trace happens to have the same suffix.
  return names
    .filter((name) => {
      if (!name.endsWith('.json')) return false;
      if (!name.endsWith('.vectors.json')) return true;
      const bundle = JSON.parse(readFileSync(join(dir, name), 'utf8'));
      return !Array.isArray(bundle?.vectors);
    })
    .sort();
}

interface TraceStep {
  stateAfter: GameState;
  sInvariant: number;
  stateHash?: string;
}

/** Every trace test must reach a comparison, including legacy snapshots without hashes. */
export function parseTrace(text: string): TraceStep[] {
  const data: unknown = JSON.parse(text);
  if (!Array.isArray(data) || data.length === 0) throw new Error('Expected a nonempty trace array');
  return data.map((step, index) => {
    if (
      !step?.stateBefore?.board ||
      !step.stateAfter?.board ||
      typeof step.move?.type !== 'string' ||
      !step.move.type ||
      step.move.type === 'chain_capture' ||
      !Number.isFinite(step.sInvariant) ||
      (step.stateHash != null && (typeof step.stateHash !== 'string' || !step.stateHash))
    ) {
      throw new Error(`Invalid trace step ${index}`);
    }
    return step as TraceStep;
  });
}
