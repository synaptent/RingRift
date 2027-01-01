/**
 * Independent replay of check_playable_ladder.py --all-openings output.
 * A pass checks availability accounting and the recorded moves. It cannot
 * certify trained weights, strength or an entire game.
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { hashGameState, legacyFingerprintGameState } from '../src/shared/engine/core';
import { createInitialGameState } from '../src/shared/engine/initialState';
import { getValidMoves } from '../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../src/shared/engine/serviceMove';
import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';
import { isPracticeOnlyBoard, rulesForNewGame } from '../src/shared/engine/standardRules';
import { BOARD_CONFIGS, type BoardType, type Move } from '../src/shared/types/game';

interface Selection {
  board_type: BoardType;
  num_players: number;
  difficulty: number;
  engine: string;
  availability: string;
  sha256: string | null;
  use_neural_net: boolean;
}

interface Probe extends Selection {
  ai_type?: string;
  effective_neural?: boolean;
  model_id?: string | null;
  model_sha256?: string | null;
  nnue_forward_passes?: number | null;
  cnn_forward_passes?: number | null;
  cnn_positions?: number | null;
  fallback_used?: boolean;
  fallback_reason?: string | null;
  refused?: boolean;
  choices?: number;
  legal?: boolean;
  move?: Move & { phase?: string };
  after?: string;
}

interface Run {
  /** Reports written before the points probe used classic initial states. */
  rules?: 'classic' | 'standard';
  inventory_size: number;
  selections: Selection[];
  probes: Probe[];
}

const key = (s: Selection) => [s.board_type, s.num_players, s.difficulty].join('/');

export async function verifyOpenings(run: Run, archive?: 'legacy-v1') {
  assert(
    run.rules === undefined || run.rules === 'classic' || run.rules === 'standard',
    'unknown opening rules'
  );
  assert(!archive || run.rules !== 'standard', 'standard rules require current fingerprints');
  const fingerprint = archive === 'legacy-v1' ? legacyFingerprintGameState : hashGameState;
  const expected = new Set<string>();
  for (const board of (Object.keys(BOARD_CONFIGS) as BoardType[]).filter(
    (type) => !isPracticeOnlyBoard(type)
  )) {
    for (const n of [2, 3, 4]) {
      for (let level = 1; level <= 10; level++) expected.add([board, n, level].join('/'));
    }
  }
  assert.equal(run.inventory_size, expected.size, 'incomplete inventory');
  const selections = new Map<string, Selection>();
  for (const s of run.selections) {
    assert(expected.delete(key(s)), key(s) + ' duplicate or unknown selection');
    assert.equal(typeof s.num_players, 'number');
    assert.equal(typeof s.difficulty, 'number');
    assert.equal(typeof s.use_neural_net, 'boolean');
    selections.set(key(s), s);
  }
  assert.equal(expected.size, 0, 'missing selections');

  let matched = 0;
  let missing = 0;
  const release = { hex8: 0, square8: 0 };
  const blocked = new Set([
    'missing_checkpoint',
    'missing_profile',
    'unconfigured',
    'quarantined',
    'checksum_mismatch',
    'load_failed',
  ]);
  for (const row of run.probes) {
    const k = key(row);
    const tier = selections.get(k);
    assert(tier, k + ' duplicate or unknown probe');
    selections.delete(k);
    for (const field of Object.keys(tier) as (keyof Selection)[]) {
      assert.equal(row[field], tier[field], k + ' changed ' + field);
    }
    if (tier.availability !== 'available') {
      assert(blocked.has(tier.availability), k + ' unresolved availability');
      assert(!row.move && !row.after && !row.legal, k + ' unavailable opponent played');
      if (['quarantined', 'checksum_mismatch'].includes(tier.availability)) {
        assert.equal(row.refused, true, k + ' did not refuse');
      }
      missing++;
      continue;
    }
    assert.equal(row.legal, true, k + ' no legal reply');
    assert.equal(row.fallback_reason, null, k + ' degraded');
    assert(row.fallback_used === undefined || row.fallback_used === false, k + ' degraded');
    assert.equal(row.ai_type, tier.engine, k + ' engine');
    assert.equal(row.effective_neural, tier.use_neural_net, k + ' evaluator');
    assert.equal(row.model_sha256, tier.sha256, k + ' file identity');
    if (tier.use_neural_net) {
      assert(
        row.model_id?.trim() && /^[a-f0-9]{64}$/.test(tier.sha256 ?? ''),
        k + ' unidentified model'
      );
      const minimax = tier.engine === 'minimax';
      const n = minimax ? row.nnue_forward_passes : row.cnn_forward_passes;
      assert(
        typeof n === 'number' && Number.isSafeInteger(n) && n > 0,
        k + ' unexercised evaluator'
      );
      if (!minimax) {
        const positions = row.cnn_positions;
        assert(
          typeof positions === 'number' && Number.isSafeInteger(positions) && positions >= n,
          k + ' invalid batch count'
        );
      }
    } else {
      assert.equal(row.model_id, null, k + ' unexpected model');
      assert.equal(tier.sha256, null, k + ' unexpected weights');
    }
    const config = {
      boardType: tier.board_type,
      numPlayers: tier.num_players,
      strictReplay: true,
      gameId: 'opening-' + k,
    };
    let engine = new CanonicalReplayEngine(config);
    if (run.rules === 'standard') {
      // Apply the rules at setup so the reserves and thresholds change too.
      const { players, timeControl } = engine.getState();
      const opening = createInitialGameState(
        config.gameId,
        config.boardType,
        players,
        timeControl,
        false,
        undefined,
        rulesForNewGame(config.boardType, config.numPlayers)
      );
      engine = new CanonicalReplayEngine({
        ...config,
        initialState: { ...opening, gameStatus: 'active' },
      });
    }
    const state = engine.getState();
    assert(row.move, k + ' missing move');
    const move = { ...row.move, id: 'first', timestamp: new Date(0), thinkTime: 0 };
    assert.equal(move.player, state.currentPlayer, k + ' actor');
    assert.equal(move.moveNumber, 1, k + ' sequence');
    assert.equal(move.phase, state.currentPhase, k + ' phase');
    const options = getValidMoves(state);
    assert.equal(row.choices, options.length, k + ' legal choices');
    const identity = moveMatchKey(move);
    assert.equal(
      options.filter((m) => moveMatchKey(m) === identity).length,
      1,
      k + ' legal identity'
    );
    const result = await engine.applyMove(move);
    assert(result.success, k + ' rejected ' + String(result.error));
    assert.equal(fingerprint(engine.getState()), row.after, k + ' state mismatch');
    matched++;
    if (row.num_players === 2 && (row.board_type === 'hex8' || row.board_type === 'square8')) {
      release[row.board_type]++;
    }
  }
  assert.equal(selections.size, 0, 'missing probes');
  return { matched, unavailable: missing, twoPlayerOpenings: release };
}

if (require.main === module) {
  verifyOpenings(JSON.parse(readFileSync(process.argv[2], 'utf8'))).then(
    (result) => {
      process.stdout.write(JSON.stringify(result, null, 2) + '\n');
    },
    (error: unknown) => {
      console.error(error);
      process.exitCode = 1;
    }
  );
}
