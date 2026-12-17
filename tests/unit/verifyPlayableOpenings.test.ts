import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { verifyOpenings as verifyCurrent } from '../../scripts/verify-playable-openings';

function verifyOpenings(data: Parameters<typeof verifyCurrent>[0]) {
  return verifyCurrent(data, 'legacy-v1');
}
it('requires ordered hashes in new opening results', async () => {
  await expect(verifyCurrent(run())).rejects.toThrow('state mismatch');
});
function run() {
  return JSON.parse(
    readFileSync(
      resolve(__dirname, '../fixtures/search-qualification/openings.json'),
      'utf8'
    )
  ) as Parameters<typeof verifyCurrent>[0];
}

describe('Opening receipts for every public board, seat count and level', () => {
  it('agrees on every advertised opening and keeps unavailable choices separate', async () => {
    await expect(verifyOpenings(run())).resolves.toEqual({
      matched: 49,
      unavailable: 71,
      twoPlayerOpenings: { hex8: 3, square8: 4 },
    });
  });
  it('requires unique selection and probe coverage', async () => {
    const missing = run();
    missing.probes.pop();
    await expect(verifyOpenings(missing)).rejects.toThrow('missing probes');
    const duplicate = run();
    duplicate.selections[1] = duplicate.selections[0];
    await expect(verifyOpenings(duplicate)).rejects.toThrow('duplicate');
  });
  it('rejects a degraded or substituted opponent', async () => {
    const data = run();
    const row = data.probes.find((p) => p.legal);
    if (!row) throw Error('no receipt');
    row.fallback_reason = 'neural_inference_failed';
    await expect(verifyOpenings(data)).rejects.toThrow('degraded');
    row.fallback_reason = null;
    row.ai_type = 'other';
    await expect(verifyOpenings(data)).rejects.toThrow('engine');
  });
  it('requires a canonical placement phase', async () => {
    const data = run();
    const row = data.probes.find((p) => p.legal);
    if (!row?.move) throw Error('no opening');
    row.move.phase = 'movement';
    await expect(verifyOpenings(data)).rejects.toThrow('phase');
  });
  it('rejects a different legal action count or result hash', async () => {
    const data = run();
    const row = data.probes.find((p) => p.legal);
    if (!row) throw Error('no receipt');
    const choices = row.choices;
    if (choices === undefined) throw Error('no legal count');
    row.choices = 1;
    await expect(verifyOpenings(data)).rejects.toThrow('legal choices');
    row.choices = choices;
    row.after = 'wrong';
    await expect(verifyOpenings(data)).rejects.toThrow('state mismatch');
  });
  it('does not accept an unresolved or falsely available selection', async () => {
    const data = run();
    const i = data.probes.findIndex((p) => !p.legal);
    data.probes[i].availability = 'available';
    await expect(verifyOpenings(data)).rejects.toThrow('changed availability');
    data.selections[i].availability = 'available';
    await expect(verifyOpenings(data)).rejects.toThrow('no legal reply');
  });
});

it('requires the actual opening forward passes and rejects hidden degradation', async () => {
  const data = run();
  const i = data.probes.findIndex((p) => p.legal && p.engine === 'mcts');
  const p = data.probes[i];
  for (const item of [data.selections[i], p])
    Object.assign(item, { use_neural_net: true, sha256: 'c'.repeat(64) });
  Object.assign(p, { effective_neural: true, model_id: 'alias', model_sha256: 'c'.repeat(64) });
  await expect(verifyOpenings(data)).rejects.toThrow('unexercised evaluator');
  Object.assign(p, { cnn_forward_passes: 2, cnn_positions: 1 });
  await expect(verifyOpenings(data)).rejects.toThrow('invalid batch count');
  Object.assign(p, { cnn_positions: 30, fallback_used: true });
  await expect(verifyOpenings(data)).rejects.toThrow('degraded');
  Object.assign(p, { fallback_used: false });
  await expect(verifyOpenings(data)).resolves.toBeDefined();
});
