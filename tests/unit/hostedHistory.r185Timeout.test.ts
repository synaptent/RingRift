import {
  HostedHistoryConflict,
  verifyHostedHistory,
} from '../../src/server/services/hostedHistory';

jest.mock('../../src/server/services/AIUserService', () => ({
  findAIUserId: jest.fn(async () => 'bot-key'),
}));

function makeTimeoutFixture(options: {
  timeoutPlayer: number;
  winner: number;
  winnerId: string | null;
  finalCurrentPlayer: number;
  includeTimeoutRow?: boolean;
  gameRulesOptions?: Record<string, unknown> | null;
  finalRulesOptions?: Record<string, unknown> | null;
}) {
  const timestamp = new Date('2026-01-01T00:00:00.000Z');
  const rowSpecs: Array<readonly ['no_placement_action' | 'timeout', number, string]> = [
    ['no_placement_action', 1, 'player-1'],
  ];
  if (options.includeTimeoutRow !== false) {
    rowSpecs.push([
      'timeout',
      options.timeoutPlayer,
      options.timeoutPlayer === 1 ? 'player-1' : 'player-2',
    ]);
  }

  const rows = rowSpecs.map(([type, player, playerId], i) => ({
    id: `row-${i}`,
    gameId: 'g-r185-timeout',
    moveNumber: i + 1,
    timestamp,
    moveType: type,
    playerId,
    position: { to: { x: 0, y: 0 } },
    moveData: {
      id: `move-${i + 1}`,
      type,
      player,
      moveNumber: i + 1,
      to: { x: 0, y: 0 },
      timestamp: timestamp.toISOString(),
    },
  }));

  const defaultRules = {
    turnProtocol: 'explicit-v2',
    departureProtocol: 'r185-v1',
  };
  const gameRules =
    options.gameRulesOptions === undefined ? defaultRules : options.gameRulesOptions;
  const finalRules =
    options.finalRulesOptions === undefined ? defaultRules : options.finalRulesOptions;

  const game = {
    player1Id: 'player-1',
    player2Id: 'player-2',
    player3Id: null,
    player4Id: null,
    maxPlayers: 2,
    status: 'completed',
    outcome: 'timeout',
    winnerId: options.winnerId,
    finalState: {
      winner: options.winner,
      currentPlayer: options.finalCurrentPlayer,
      ...(finalRules !== null ? { rulesOptions: finalRules } : {}),
    },
    gameState: {
      _checkpoint: rows.length,
      _stateHash: 'state-hash-1',
      ...(gameRules !== null ? { rulesOptions: gameRules } : {}),
      moveHistory: rows.map((row) => row.moveData),
      result: {
        winner: options.winner,
        reason: 'timeout',
      },
    },
  };

  return { game, rows };
}

describe('verifyHostedHistory r185-v1 recorded timeout regression (RR15-2)', () => {
  it('accepts a valid explicit-v2 + r185-v1 recorded timeout where finalState.currentPlayer equals winner', async () => {
    // Per applyRecordedDeparture() in src/shared/engine/recordedDeparture.ts:55-56,
    // a recorded timeout by player 2 sets finalState.winner = 1 AND finalState.currentPlayer = 1.
    const { game, rows } = makeTimeoutFixture({
      timeoutPlayer: 2,
      winner: 1,
      winnerId: 'player-1',
      finalCurrentPlayer: 1,
    });

    // Fails on unpatched origin/main (d375d1ffe) with:
    // HostedHistoryConflict: Timeout winner owned the expired clock
    await expect(verifyHostedHistory(game, rows)).resolves.toBeUndefined();
  });

  it('rejects a corrupt r185-v1 recorded timeout where the recorded timeout move belongs to the winner', async () => {
    const { game, rows } = makeTimeoutFixture({
      timeoutPlayer: 1,
      winner: 1,
      winnerId: 'player-1',
      finalCurrentPlayer: 2,
    });

    await expect(verifyHostedHistory(game, rows)).rejects.toThrow(HostedHistoryConflict);
    await expect(verifyHostedHistory(game, rows)).rejects.toThrow(/expired clock/i);
  });

  it.each([
    ['both rulesOptions omitted', null, null],
    [
      'turnProtocol omitted (r185-v1 alone)',
      { departureProtocol: 'r185-v1' },
      { departureProtocol: 'r185-v1' },
    ],
    [
      'departureProtocol omitted (explicit-v2 alone)',
      { turnProtocol: 'explicit-v2' },
      { turnProtocol: 'explicit-v2' },
    ],
    [
      'split config: gameState explicit-v2 only vs finalState both flags',
      { turnProtocol: 'explicit-v2' },
      { turnProtocol: 'explicit-v2', departureProtocol: 'r185-v1' },
    ],
  ])(
    'rejects a contradictory timeout row when protocol gate is not satisfied (%s)',
    async (_label, gameRulesOptions, finalRulesOptions) => {
      // Per Codex 05-TIMEOUT-PROTOCOL.md: keeping the positive timeout row (seat 2)
      // while removing/splitting the explicit-v2 + r185-v1 pair must NOT bypass the
      // finalState.currentPlayer === winner expired-clock rejection.
      const { game, rows } = makeTimeoutFixture({
        timeoutPlayer: 2,
        winner: 1,
        winnerId: 'player-1',
        finalCurrentPlayer: 1,
        gameRulesOptions,
        finalRulesOptions,
      });

      await expect(verifyHostedHistory(game, rows)).rejects.toThrow(HostedHistoryConflict);
      await expect(verifyHostedHistory(game, rows)).rejects.toThrow(/expired clock/i);
    }
  );

  it('preserves unrecorded timeout controls (accepts loser-on-clock, rejects winner-on-clock)', async () => {
    const validLegacy = makeTimeoutFixture({
      timeoutPlayer: 2,
      winner: 1,
      winnerId: 'player-1',
      finalCurrentPlayer: 2,
      includeTimeoutRow: false,
      gameRulesOptions: null,
      finalRulesOptions: null,
    });
    await expect(verifyHostedHistory(validLegacy.game, validLegacy.rows)).resolves.toBeUndefined();

    const invalidLegacy = makeTimeoutFixture({
      timeoutPlayer: 2,
      winner: 1,
      winnerId: 'player-1',
      finalCurrentPlayer: 1,
      includeTimeoutRow: false,
      gameRulesOptions: null,
      finalRulesOptions: null,
    });
    await expect(verifyHostedHistory(invalidLegacy.game, invalidLegacy.rows)).rejects.toThrow(
      HostedHistoryConflict
    );

    const missingRowR185 = makeTimeoutFixture({
      timeoutPlayer: 2,
      winner: 1,
      winnerId: 'player-1',
      finalCurrentPlayer: 1,
      includeTimeoutRow: false,
    });
    await expect(verifyHostedHistory(missingRowR185.game, missingRowR185.rows)).rejects.toThrow(
      HostedHistoryConflict
    );
  });
});
