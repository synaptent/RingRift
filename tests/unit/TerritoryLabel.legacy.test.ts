import { createHash } from 'node:crypto';
import { CanonicalReplayEngine } from '../../src/shared/replay/CanonicalReplayEngine';
import { legacyFingerprintGameState as hashGameState } from '../../src/shared/engine/core';
import { getValidMoves } from '../../src/shared/engine/orchestration/turnOrchestrator';
import { matchesTerritoryDecision } from '../../src/shared/engine/aggregates/TerritoryAggregate';
import type { Move } from '../../src/shared/types/game';
import archived from '../fixtures/territory-label-148.json';

test('an old sandbox label on an isolated cell preserves all 156 position fingerprints', async () => {
  const reader = new CanonicalReplayEngine({
    gameId: 'old-label',
    boardType: 'square8',
    numPlayers: 2,
    strictReplay: true,
  });
  const hash = createHash('sha256');
  for (const record of archived.history) {
    const m = {
      ...record,
      id: String(record.moveNumber),
      timestamp: new Date(0),
      thinkTime: 0,
    } as Move;
    if (m.moveNumber === 148) {
      const state = reader.getState();
      const options = getValidMoves(state);
      const first = options.find((o) => o.type === m.type);
      expect(first?.disconnectedRegions).toEqual([
        { spaces: [{ x: 7, y: 2 }], controllingPlayer: 2, isDisconnected: true },
      ]);
      const region = m.disconnectedRegions?.[0];
      const inside = state.board.markers.get('7,2');
      if (!region || !inside) throw new Error('Missing archived island or marker');
      expect(region.controllingPlayer).toBe(1);
      const valid = (s = state, x = m) => matchesTerritoryDecision(s, x, getValidMoves(s));
      expect(valid({ ...state, rulesOptions: { turnProtocol: 'explicit-v2' } })).toBe(false);
      const markers = new Map(state.board.markers);
      for (const [key, marker] of markers) if (marker.player === 1) markers.delete(key);
      expect(valid({ ...state, board: { ...state.board, markers } })).toBe(false);
      expect(
        valid(state, { ...m, disconnectedRegions: [{ ...region, controllingPlayer: 3 }] })
      ).toBe(false);
      expect(
        valid(state, {
          ...m,
          disconnectedRegions: [{ ...region, spaces: [...region.spaces, { x: 7, y: 1 }] }],
        })
      ).toBe(false);
      markers.set('7,2', { ...inside, player: 1 });
      markers.set('4,6', { ...inside, position: { x: 4, y: 6 }, player: 1 });
      expect(valid({ ...state, board: { ...state.board, markers } })).toBe(false);
      expect(valid()).toBe(true);
    }
    const result = await reader.applyMove(m);
    expect(result.success).toBe(true);
    const s = reader.getState();
    if (m.moveNumber === 148) {
      expect(s.board.collapsedSpaces.get('7,2')).toBe(2);
      expect(getValidMoves(s).map((o) => o.type)).toEqual([
        'eliminate_rings_from_stack',
        'eliminate_rings_from_stack',
      ]);
    }
    hash.update(hashGameState(s) + '\n');
  }
  expect(reader.getState().winner).toBe(1);
  expect(hash.digest('hex')).toBe(archived.trajectory);
});
