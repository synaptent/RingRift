/** Apply only known examples in existing v2 bundles. Keep hand-authored cases. */
import fs from 'node:fs';
import path from 'node:path';
import type { ContractTestVector } from '../src/shared/engine/contracts';

export const vectorDir = path.resolve(__dirname, '../tests/fixtures/contract-vectors/v2');
export type BundleUpdates = Record<string, ContractTestVector[]>;

export function mergeVectors(existing: ContractTestVector[], updates: ContractTestVector[]) {
  const changes = new Map(updates.map((v) => [v.id, v]));
  if (
    changes.size !== updates.length ||
    new Set(existing.map((v) => v.id)).size !== existing.length
  )
    throw new Error('Duplicate contract vector ID');
  const merged = existing.map((v) => {
    const next = changes.get(v.id);
    changes.delete(v.id);
    return next ?? v;
  });
  return [...merged, ...changes.values()];
}

export async function writeBundles(dir: string, updates: BundleUpdates, checkOnly = false) {
  const { format, resolveConfig } = await import('prettier');
  const pending = new Map<string, string>();
  const config = await resolveConfig(__filename);
  for (const [name, vectors] of Object.entries(updates)) {
    const dest = path.join(dir, name + '.vectors.json');
    const previous = fs.readFileSync(dest, 'utf8');
    const data = JSON.parse(previous);
    data.vectors = mergeVectors(data.vectors, vectors);
    data.count = data.vectors.length;
    data.categories = [
      ...new Set([...data.categories, ...data.vectors.map((v: ContractTestVector) => v.category)]),
    ];
    // Use the fixture revision date instead of the wall clock.
    data.generated = '2026-12-16T07:46:00.000Z';
    const content = await format(JSON.stringify(data, null, 2), { ...config, filepath: dest });
    if (previous !== content) pending.set(dest, content);
  }
  if (checkOnly && pending.size)
    throw new Error(
      'Contract vectors differ: ' +
        [...pending.keys()].map((file) => path.basename(file)).join(', ')
    );
  for (const [file, content] of pending) fs.writeFileSync(file, content);
}

export function runGenerator(build: () => BundleUpdates) {
  const args = process.argv.slice(2);
  if (args.length > 1 || (args.length === 1 && args[0] !== '--check'))
    throw new Error('Expected no flags or --check');
  void writeBundles(vectorDir, build(), args[0] === '--check').catch((error) => {
    console.error(error);
    process.exitCode = 1;
  });
}
