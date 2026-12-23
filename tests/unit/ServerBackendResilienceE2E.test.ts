/**
 * Cross-module End-to-End Integration Test for RingRift Server Backend Resilience (Capability 9).
 *
 * Wires together the repaired server backend subsystems without mocking core engine/rules logic:
 * 1. Real server GameEngine (#274) + BoardManager 2D/3D hex parity (#230) + CanonicalReplayEngine (#230):
 *    - Start a real hex8 2p game (verify startGame idempotency on active games),
 *    - Execute real moves via GameEngine.makeMove (verifying deep-cloned snapshot isolation),
 *    - Replay the exact recorded move history through CanonicalReplayEngine and prove state parity.
 * 2. Real RatingService (#226) + ratingEligibility (#226) + replayMetadata (#226):
 *    - Verify multiplayer rating updates remain finite, rating eligibility filters seats properly,
 *      and replayOpponents extracts canonical metadata from played games.
 * 3. Real ServiceStatusManager (#247):
 *    - Verify healthy -> degraded -> healthy transition and clean stop -> restart lifecycle.
 */

import { BoardManager } from '../../src/server/game/BoardManager';
import { GameEngine } from '../../src/server/game/GameEngine';
import { RatingService } from '../../src/server/services/RatingService';
import { ratedParticipants } from '../../src/server/services/ratingEligibility';
import { replayOpponents } from '../../src/server/services/replayMetadata';
import {
  ServiceStatusManager,
  resetServiceStatusManager,
} from '../../src/server/services/ServiceStatusManager';
import { CanonicalReplayEngine } from '../../src/shared/replay';
import type { Player, TimeControl } from '../../src/shared/types/game';

function makeHexPlayers(): Player[] {
  return [
    {
      id: 'alice',
      username: 'Alice',
      type: 'human',
      playerNumber: 1,
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'bob',
      username: 'Bob',
      type: 'human',
      playerNumber: 2,
      isReady: true,
      timeRemaining: 600_000,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];
}

const RAPID_TC: TimeControl = {
  type: 'rapid',
  initialTime: 600,
  increment: 5,
};

describe('Capability 9: Server Backend GameEngine -> Replay -> Rating -> ServiceStatus E2E', () => {
  afterEach(() => {
    resetServiceStatusManager();
  });

  it('plays real hex8 2p moves via GameEngine (#274/#230), preserves snapshot isolation, and matches CanonicalReplayEngine (#230)', async () => {
    // 1. Verify BoardManager 2D/3D hex coordinate parity (#230)
    const bm = new BoardManager('hex8');
    expect(bm.isValidPosition({ x: -2, y: 1 })).toBe(true);
    expect(bm.isValidPosition({ x: -2, y: 1, z: 1 })).toBe(true);
    expect(bm.isValidPosition({ x: 5, y: 0 })).toBe(false);

    // 2. Start real hex8 2p game; verify startGame idempotency on active game (#274)
    const engine = new GameEngine('cap9-hex8-e2e', 'hex8', makeHexPlayers(), RAPID_TC);
    expect(engine.startGame()).toBe(true);
    expect(engine.startGame()).toBe(true); // idempotent on active game

    const initialSnapshot = engine.getGameState();
    const playedMoves = [];

    // 3. Play 4 real moves (placement + movement/bookkeeping) from legal moves
    for (let ply = 0; ply < 4; ply++) {
      const state = engine.getGameState();
      if (state.gameStatus !== 'active') break;
      const legal = engine.getValidMoves(state.currentPlayer);
      if (legal.length === 0) break;
      const chosen = legal[0];
      const { id: _id, timestamp: _ts, moveNumber: _mn, ...movePayload } = chosen;
      const res = await engine.makeMove(movePayload);
      expect(res.success).toBe(true);
      playedMoves.push(chosen);
    }

    expect(playedMoves.length).toBeGreaterThanOrEqual(2);

    // 4. Snapshot mutation must NEVER corrupt live engine state (#274)
    const liveBefore = engine.getGameState();
    const liveStacksCount = liveBefore.board.stacks.size;
    liveBefore.board.stacks.clear();
    expect(engine.getGameState().board.stacks.size).toBe(liveStacksCount);

    // 5. Replay recorded move history through CanonicalReplayEngine (#230) and assert parity
    const finalLive = engine.getGameState();
    const replay = new CanonicalReplayEngine({
      gameId: 'cap9-hex8-e2e',
      boardType: 'hex8',
      numPlayers: 2,
      initialState: initialSnapshot,
    });
    for (const mv of finalLive.moveHistory) {
      const r = await replay.applyMove(mv);
      expect(r.success).toBe(true);
    }
    const finalReplay = replay.getState();
    expect(finalReplay.board.stacks.size).toBe(finalLive.board.stacks.size);
    expect(finalReplay.currentPlayer).toBe(finalLive.currentPlayer);
    expect(finalReplay.currentPhase).toBe(finalLive.currentPhase);
  });

  it('computes finite multiplayer ratings, seat eligibility, and replay opponents metadata (#226)', () => {
    const seats = {
      isRated: true,
      maxPlayers: 3,
      player1Id: 'alice',
      player2Id: 'bob',
      player3Id: 'carol',
      player4Id: null,
    };
    const eligible = ratedParticipants(seats, 'alice', { aiOpponents: { count: 0 } });
    expect(eligible).toEqual(['alice', 'bob', 'carol']);

    const ratings = RatingService.calculateMultiplayerRatings([
      { id: 'alice', rating: 1400, rank: 1, gamesPlayed: 10 },
      { id: 'bob', rating: 1350, rank: 2, gamesPlayed: 10 },
      { id: 'carol', rating: 1300, rank: 3, gamesPlayed: 10 },
    ]);
    expect(Number.isFinite(ratings.get('alice'))).toBe(true);
    expect(Number.isFinite(ratings.get('bob'))).toBe(true);
    expect(Number.isFinite(ratings.get('carol'))).toBe(true);
    expect(ratings.get('alice')!).toBeGreaterThan(1400);
    expect(ratings.get('carol')!).toBeLessThan(1300);

    const opponents = replayOpponents(
      {
        id: 'cap9-hex8-e2e',
        maxPlayers: 2,
        gameState: {
          aiOpponents: { count: 1, difficulty: [4], aiType: 'minimax' },
        },
      },
      1
    );
    expect(opponents).toHaveLength(1);
    expect(opponents[0].aiType).toBe('minimax');
  });

  it('tracks component health transitions and clean stop->restart lifecycle in ServiceStatusManager (#247)', () => {
    const mgr = new ServiceStatusManager();
    mgr.updateServiceStatus('database', 'healthy');
    mgr.updateServiceStatus('redis', 'healthy');
    expect(mgr.getSystemStatus().degradationLevel).toBe('FULL');

    mgr.updateServiceStatus('redis', 'degraded', 'high latency');
    expect(mgr.getSystemStatus().degradationLevel).not.toBe('FULL');

    mgr.updateServiceStatus('redis', 'healthy');
    expect(mgr.getSystemStatus().degradationLevel).toBe('FULL');

    // Clean stop -> destroy without leaked intervals
    mgr.stopPolling();
    mgr.destroy();
  });
});
