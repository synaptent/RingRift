import { replayOpponents } from '../../../src/server/services/replayMetadata';
import { reconstructStateAtMove } from '../../../src/shared/engine/replayHelpers';
import { adaptHistoryToGameRecord } from '../../../src/client/services/ReplayService';
import type { GameHistoryResponse, GameDetailsResponse } from '../../../src/client/services/api';

describe('ReplayService adaptHistoryToGameRecord – outcome mapping', () => {
  function createHistory(overrides: Partial<GameHistoryResponse> = {}): GameHistoryResponse {
    return {
      gameId: 'history-game-1',
      moves: [],
      totalMoves: 0,
      ...overrides,
    };
  }

  function createDetails(overrides: Partial<GameDetailsResponse> = {}): GameDetailsResponse {
    const baseTimestamp = new Date('2024-01-01T00:00:00Z').toISOString();
    return {
      id: 'history-game-1',
      status: 'completed',
      boardType: 'square8',
      maxPlayers: 2,
      isRated: false,
      allowSpectators: true,
      players: [
        { id: 'p1', username: 'P1', rating: 1200 },
        { id: 'p2', username: 'P2', rating: 1200 },
      ],
      winner: null,
      createdAt: baseTimestamp,
      updatedAt: baseTimestamp,
      startedAt: baseTimestamp,
      endedAt: baseTimestamp,
      moveCount: 0,
      ...overrides,
    };
  }

  it('accepts an earlier history when the game is still active', () => {
    const details = createDetails({ status: 'active', moveCount: 1 });
    expect(adaptHistoryToGameRecord(createHistory(), details).record.moves).toEqual([]);
  });

  it.each(['completed', 'abandoned', 'finished'])(
    'rejects an empty history when a game marked %s has recorded moves',
    (status) => {
      const details = createDetails({ status, moveCount: 1 });
      expect(() => adaptHistoryToGameRecord(createHistory(), details)).toThrow(
        /move counts disagree/i
      );
    }
  );

  describe('opponent identity during a local substitution', () => {
    const details = createDetails({
      maxPlayers: 3,
      moveCount: 1,
      players: [{ id: 'p1', username: 'P1', rating: 1200 }],
    });
    const playerId = `ai-${details.id}-2`;
    const opponents = replayOpponents(
      {
        id: details.id,
        maxPlayers: details.maxPlayers,
        gameState: {
          aiOpponents: { count: 2, difficulty: [8, 8] },
          _localOpponents: [playerId],
          _opponentChanges: [{ playerId, afterMove: 1 }],
        },
      },
      1
    );
    const history = createHistory({
      totalMoves: 1,
      moves: [
        {
          moveNumber: 1,
          playerId: 'p1',
          playerName: 'P1',
          moveType: 'place_ring',
          moveData: { type: 'place_ring', player: 1, to: { x: 2, y: 3 }, placementCount: 1 },
          timestamp: details.createdAt,
        },
      ],
    });
    const adapt = (aiPlayers: NonNullable<GameHistoryResponse['aiPlayers']>) =>
      adaptHistoryToGameRecord({ ...history, aiPlayers }, details).record;

    it('changes only the selected bot when both start at the same level without IDs', () => {
      const record = adapt(opponents);
      const names = (step: number) =>
        reconstructStateAtMove(record, step).players.map((p) => p.username);
      expect(names(0)).toEqual(['P1', 'AI (Level 8)', 'AI (Level 8)']);
      expect(names(1)).toEqual(['P1', 'Local AI (weaker)', 'AI (Level 8)']);
    });

    it('allows identical display names on distinct player IDs', () => {
      const record = adapt(
        opponents.map((p) => ({
          ...p,
          id: 'bot-' + p.playerNumber,
          username: 'AI (Level 8)',
        }))
      );
      expect(reconstructStateAtMove(record, 1).players.map((p) => p.username)).toEqual([
        'P1',
        'Local AI (weaker)',
        'AI (Level 8)',
      ]);
    });

    it.each([
      ['an explicit bot ID', 'bot', 'bot'],
      ['a generated bot ID', 'player3', undefined],
      ['a human ID', 'p1', undefined],
    ] as const)('rejects a collision with %s', (_description, id, otherId) => {
      const ambiguous = [
        { ...opponents[0], id },
        { ...opponents[1], ...(otherId && { id: otherId }) },
      ];
      expect(() => adapt(ambiguous)).toThrow('Duplicate replay player identity');
    });
  });

  it('retains local identity and rejects a substitution attributed to a human seat', () => {
    const ai = {
      playerNumber: 2,
      playerType: 'ai' as const,
      username: 'Local AI (weaker)',
      aiMode: 'local_heuristic' as const,
      localAfterMove: 0,
      requestedDifficulty: 8,
    };
    const history = createHistory({ aiPlayers: [ai] });
    const details = createDetails({ players: [{ id: 'p1', username: 'Human', rating: 1200 }] });
    const { record } = adaptHistoryToGameRecord(history, details);
    expect(record.players[1]).toEqual(ai);
    expect(record.metadata.tags).toContain('local_opponent');
    expect(record.metadata.eligibleForTraining).toBe(false);
    expect(() => adaptHistoryToGameRecord(history, createDetails())).toThrow('opponent');
    expect(() => adaptHistoryToGameRecord({ ...history, aiPlayers: [ai, ai] }, details)).toThrow(
      'opponent'
    );
    expect(() =>
      adaptHistoryToGameRecord({ ...history, aiPlayers: [{ ...ai, localAfterMove: 12 }] }, details)
    ).toThrow('opponent');
  });

  it('preserves every saved score and marks absent counters as unavailable', () => {
    const finalScore = {
      ringsEliminated: { 1: 3, 2: 2 },
      territorySpaces: { 1: 6, 2: 12 },
      ringsRemaining: { 1: 15, 2: 16 },
    };
    const result = { reason: 'timeout' as const, winner: 2, finalScore };
    const { record } = adaptHistoryToGameRecord(createHistory({ result }), createDetails());
    expect(record.finalScore).toEqual(finalScore);
    const unknown = adaptHistoryToGameRecord(createHistory(), createDetails()).record;
    expect(unknown.metadata.tags).toContain('score_unavailable');
    expect(unknown.finalScore.ringsRemaining).toEqual({});
    expect(() =>
      adaptHistoryToGameRecord(
        createHistory({
          result: { ...result, finalScore: { ...finalScore, territorySpaces: { 1: 6 } } },
        }),
        createDetails()
      )
    ).toThrow(/score/);
  });

  it.each(['unsupported', 'winnerless timeout', 'outside winner'])(
    'rejects an inconsistent result (%s)',
    (issue) => {
      const history = createHistory({ result: { reason: 'timeout', winner: 2 } });
      if (issue === 'unsupported') Object.assign(history.result!, { reason: 'mystery' });
      if (issue === 'winnerless timeout') Object.assign(history.result!, { winner: null });
      const details = createDetails(
        issue === 'outside winner' ? { winner: { id: 'not-here', username: 'Guest' } } : {}
      );
      expect(() => adaptHistoryToGameRecord(history, details)).toThrow(/winner|reason|outcome/i);
    }
  );

  it.each(['draw', 'game_completed', 'abandonment', 'resignation', 'timeout'] as const)(
    'does not infer a winner from stale account details when %s explicitly has none',
    (reason) => {
      const history = createHistory({ result: { reason, winner: null } });
      const details = createDetails({ winner: { id: 'p1', username: 'P1' } });
      expect(() => adaptHistoryToGameRecord(history, details)).toThrow(
        /inconsistent replay winner/i
      );
    }
  );

  it('uses the swapped account only for an omitted winner and checks explicit seats', () => {
    const moves = ['place_ring', 'move_stack', 'swap_sides'].map((moveType, index) => ({
      moveNumber: index + 1,
      moveType,
      playerId: index === 2 ? 'p2' : 'p1',
      playerName: index === 2 ? 'P2' : 'P1',
      moveData: {
        player: index === 2 ? 2 : 1,
        ...(index === 0 ? { to: { x: 3, y: 3 }, placementCount: 1 } : {}),
        ...(index === 1 ? { from: { x: 3, y: 3 }, to: { x: 4, y: 3 } } : {}),
      },
      timestamp: '2026-01-01T00:00:00Z',
    }));
    const details = createDetails({
      winner: { id: 'p1', username: 'P1' },
      moveCount: moves.length,
    });
    const read = (result: GameHistoryResponse['result']) =>
      adaptHistoryToGameRecord(createHistory({ moves, totalMoves: moves.length, result }), details)
        .record;
    expect(read({ reason: 'timeout' }).winner).toBe(2);
    expect(read({ reason: 'timeout', winner: 2 }).winner).toBe(2);
    expect(() => read({ reason: 'timeout', winner: 1 })).toThrow(/inconsistent replay winner/i);
    expect(() => read({ reason: 'timeout', winner: null })).toThrow(/inconsistent replay winner/i);
  });

  it('maps terminal reason game_completed to GameOutcome draw', () => {
    const history: GameHistoryResponse = createHistory({
      result: {
        // Structural stalemate / generic completion
        reason: 'game_completed' as any,
        winner: null,
      },
    });

    const details: GameDetailsResponse = createDetails();

    const { record } = adaptHistoryToGameRecord(history, details);

    expect(record.outcome).toBe('draw');
  });

  it('passes through canonical GameOutcome reasons unchanged', () => {
    const canonicalReasons: Array<NonNullable<GameHistoryResponse['result']>> = [
      { reason: 'ring_elimination', winner: 1 },
      { reason: 'territory_control', winner: 1 },
      { reason: 'last_player_standing', winner: 1 },
      { reason: 'timeout', winner: 1 },
      { reason: 'resignation', winner: 1 },
      { reason: 'draw', winner: null },
      { reason: 'abandonment', winner: null },
    ];

    const details = createDetails();

    canonicalReasons.forEach((result) => {
      const history = createHistory({ result });
      const { record } = adaptHistoryToGameRecord(history, details);
      expect(record.outcome).toBe(result.reason);
    });
  });
});

describe('Replay transport', () => {
  const details: GameDetailsResponse = {
    id: 'fixture',
    status: 'completed',
    boardType: 'hex8',
    maxPlayers: 3,
    isRated: false,
    allowSpectators: false,
    players: [{ id: 'alice', username: 'Alice', rating: 1400 }],
    createdAt: '2026-01-01',
    updatedAt: '2026-01-02',
    moveCount: 1,
  };
  const payload = {
    type: 'recovery_slide',
    player: 3,
    recoveryOption: 2,
    recoveryMode: 'line',
    collapsePositions: [{ x: 0, y: 1, z: -1 }],
    extractionStacks: [],
    to: { x: 1, y: -1, z: 0 },
  };
  const entry = {
    playerId: 'alice',
    playerName: 'Alice',
    timestamp: '2026-01-01',
    moveType: 'move_stack',
    moveNumber: 1,
    moveData: payload,
  };
  const history: GameHistoryResponse = {
    gameId: 'fixture',
    totalMoves: 1,
    moves: [entry],
    result: { winner: 3, reason: 'timeout' },
    rngSeed: 0,
    rulesOptions: { ringsPerPlayer: 12 },
  };
  it.each([
    { x: 2, y: 6, z: null },
    { x: 1, y: 0, z: -1 },
  ])('reads an older AI placement with null optional fields at %j', (to) => {
    const moveData = {
      type: 'place_ring',
      player: 2,
      moveNumber: 1,
      placementCount: 1,
      placedOnStack: false,
      to,
      from: null,
      captureTarget: null,
      formedLines: null,
      collapsedMarkers: null,
      eliminationContext: null,
      recoveryOption: null,
      disconnectedRegions: null,
    };
    const { record, movesForDisplay } = adaptHistoryToGameRecord(
      { ...history, moves: [{ ...entry, moveData }] },
      { ...details, boardType: to.z === null ? 'square8' : 'hex8' }
    );
    for (const m of [record.moves[0], movesForDisplay[0]]) {
      expect(m.to).toStrictEqual(to.z === null ? { x: 2, y: 6 } : to);
      expect(m).not.toHaveProperty('from');
      expect(m.placedOnStack).toBe(false);
    }
  });
  it.each([
    { player: null },
    { type: null },
    { moveNumber: null },
    { to: { x: null, y: 2, z: null } },
    { collapsePositions: [null] },
  ])('rejects null required move fields %j', (fields) => {
    expect(() =>
      adaptHistoryToGameRecord(
        { ...history, moves: [{ ...entry, moveData: { ...payload, ...fields } }] },
        details
      )
    ).toThrow(/move 1/);
  });
  it('retains AI seats and rich decisions in display and replay', () => {
    const { record, movesForDisplay } = adaptHistoryToGameRecord(history, details);
    expect(record).toMatchObject({
      numPlayers: 3,
      winner: 3,
      outcome: 'timeout',
      rngSeed: 0,
      rulesOptions: history.rulesOptions,
    });
    expect(record.players.map((p) => p.playerType)).toEqual(['human', 'ai', 'ai']);
    expect(record.moves[0]).toMatchObject(payload);
    expect(movesForDisplay[0]).toMatchObject(payload);
  });
  it('keeps original human seat numbers when there are gaps', () => {
    const { record } = adaptHistoryToGameRecord(history, {
      ...details,
      players: [{ ...details.players[0], playerNumber: 2 }],
    });
    expect(record.players.map((p) => p.playerType)).toEqual(['ai', 'human', 'ai']);
    expect(record.players[1].username).toBe('Alice');
  });
  it.each([
    { moveNumber: 0 },
    { moveData: { ...payload, type: 'place_ring', placementCount: 0 } },
    { moveData: { ...payload, moveNumber: 2 } },
    { moveNumber: 2 },
    { moveData: { ...payload, player: 4 } },
    { playerId: 'unknown', moveData: {} },
  ])('rejects ambiguous history %j', (fields) => {
    expect(() =>
      adaptHistoryToGameRecord({ ...history, moves: [{ ...entry, ...fields }] }, details)
    ).toThrow(/move 1\b/i);
  });
  it('rejects inconsistent files or board identity', () => {
    expect(() => adaptHistoryToGameRecord(history, { ...details, id: 'other' })).toThrow();
    expect(() => adaptHistoryToGameRecord(history, { ...details, boardType: 'bogus' })).toThrow();
    expect(() => adaptHistoryToGameRecord({ ...history, totalMoves: 2 }, details)).toThrow(
      /move 2\b/i
    );
  });
});
