import { verifyHostedHistory } from '../../src/server/services/hostedHistory';
import { findAIUserId } from '../../src/server/services/AIUserService';

jest.mock('../../src/server/services/AIUserService', () => ({
  findAIUserId: jest.fn(async () => 'bot-key'),
}));

function swapped() {
  const timestamp = new Date(0);
  const rows = (
    [
      ['no_placement_action', 1, 'a'],
      ['swap_sides', 2, 'bot-key'],
      ['no_placement_action', 2, 'a'],
      ['no_placement_action', 1, 'bot-key'],
    ] as const
  ).map(([type, player, playerId], i) => ({
    id: 'row-' + i,
    gameId: 'g',
    moveNumber: i + 1,
    timestamp,
    moveType: type,
    playerId,
    position: { to: { x: 0, y: 0 } },
    moveData: {
      id: '',
      type,
      player,
      moveNumber: i + 1,
      to: { x: 0, y: 0 },
      timestamp: timestamp.toISOString(),
    },
  }));
  const history = rows.map((row) => ({ ...row.moveData, id: row.id }));
  const game = {
    player1Id: 'a',
    player2Id: null,
    player3Id: null,
    player4Id: null,
    maxPlayers: 2,
    gameState: {
      _checkpoint: rows.length,
      _stateHash: 'guard',
      aiOpponents: { count: 1 },
      moveHistory: history,
    },
  };
  return { game, rows };
}

describe('hosted checkpoint ownership independent of game legality', () => {
  beforeEach(() => jest.clearAllMocks());
  it('checks the original bot for the swap and follows both owners after the swap', async () => {
    const { game, rows } = swapped();
    await verifyHostedHistory(game, rows);
    expect(findAIUserId).toHaveBeenCalledTimes(1);
  });
  it.each([0, 1, 2, 3])('rejects a different owner at index %i', async (i) => {
    const { game, rows } = swapped();
    rows[i] = { ...rows[i], playerId: rows[i].playerId === 'a' ? 'bot-key' : 'a' };
    await expect(verifyHostedHistory(game, rows)).rejects.toThrow('move ' + (i + 1));
  });
  it.each([
    [1, null],
    [2, 'a'],
  ] as const)(
    'resolves saved winner %i against the original accounts after a swap',
    async (winner, winnerId) => {
      const { game, rows } = swapped();
      const won = {
        ...game,
        status: 'completed',
        outcome: 'resignation',
        winnerId,
        finalState: { winner },
        gameState: { ...game.gameState, result: { winner, reason: 'resignation' } },
      };
      await verifyHostedHistory(won, rows);
      await expect(
        verifyHostedHistory({ ...won, winnerId: winnerId ? null : 'a' }, rows)
      ).rejects.toThrow(/winner/i);
    }
  );
  it('does not create an account if the recorded AI user has gone', async () => {
    const { game, rows } = swapped();
    jest.mocked(findAIUserId).mockResolvedValueOnce(undefined);
    await expect(verifyHostedHistory(game, rows)).rejects.toThrow('move 2');
  });
  it('does not assign ownership by uploader on imported rows', async () => {
    const { game, rows } = swapped();
    await verifyHostedHistory(
      { ...game, gameState: {} },
      rows.map((r) => ({ ...r, playerId: 'uploader' }))
    );
    expect(findAIUserId).not.toHaveBeenCalled();
  });
});
