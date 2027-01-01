/**
 * Preview self-play databases with mid-game starting positions. As before,
 * a single matching sample flags the entire database, including other games.
 * Stop writers and back up matching files before explicitly deleting them.
 *
 * TS_NODE_PROJECT=tsconfig.server.json npx ts-node scripts/cleanup-bad-selfplay-dbs.ts [--dry-run | --delete]
 */
import { gunzipSync } from 'node:zlib';
import { runCleanup } from './selfplayDbCleanup';

const SAMPLE_GAMES_PER_DB = 25;

if (require.main === module) {
  runCleanup('bad', (db) => {
    const games = db
      .prepare<[number], { game_id: string }>(
        'SELECT game_id FROM games ORDER BY created_at DESC LIMIT ?'
      )
      .all(SAMPLE_GAMES_PER_DB);
    const opening = db.prepare<
      [string],
      { initial_state_json: string | Buffer; compressed: number }
    >('SELECT initial_state_json, compressed FROM game_initial_state WHERE game_id = ?');
    for (const { game_id: id } of games) {
      const row = opening.get(id);
      if (!row) continue;
      const json = row.initial_state_json;
      const payload = row.compressed && Buffer.isBuffer(json) ? gunzipSync(json) : json;
      const state = JSON.parse(payload.toString()) as {
        moveHistory?: unknown;
        board?: { stacks?: unknown };
      } | null;
      const moves = Array.isArray(state?.moveHistory) ? state.moveHistory.length : 0;
      const stacks = state?.board?.stacks;
      const stackCount = stacks && typeof stacks === 'object' ? Object.keys(stacks).length : 0;
      if (moves || stackCount)
        return `mid-game snapshot for game ${id}, moveHistory length ${moves}, board.stacks has ${stackCount} entries`;
    }
    return undefined;
  });
}
