import fs from 'node:fs';
import path from 'node:path';
import { buildExtendedBundles } from '../../scripts/generate-extended-contract-vectors';
import { mergeVectors, vectorDir } from '../../scripts/contractVectorBundles';
import type { ContractTestVector } from '../../src/shared/engine/contracts';

describe('Deterministic extended contract generation', () => {
  it('rebuilds the checked-in actions without writing or dropping hand-authored inputs', () => {
    const updates = buildExtendedBundles();
    expect(Object.keys(updates)).toHaveLength(9);
    for (const [name, cases] of Object.entries(updates)) {
      const { vectors } = JSON.parse(
        fs.readFileSync(path.join(vectorDir, name + '.vectors.json'), 'utf8')
      );
      expect(cases.length).toBeGreaterThan(0);
      expect(JSON.parse(JSON.stringify(mergeVectors(vectors, cases)))).toEqual(vectors);
    }
  });
  it('rejects ambiguous identifiers and preserves independent cases', () => {
    const one = { id: 'one' } as ContractTestVector;
    const other = { id: 'other' } as ContractTestVector;
    const next = { ...one, description: 'revised' };
    expect(mergeVectors([one, other], [next])).toEqual([next, other]);
    expect(() => mergeVectors([one, one], [next])).toThrow('Duplicate');
    expect(() => mergeVectors([other], [one, next])).toThrow('Duplicate');
  });
});
