import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { ReplayPanel } from '../../../src/client/components/ReplayPanel';
import type { BoardType } from '../../../src/shared/types/game';
import { gameApi } from '../../../src/client/services/api';

jest.mock('../../../src/client/contexts/AuthContext', () => ({
  useAuth: () => ({ user: { id: 'p1' } }),
}));
jest.mock('../../../src/client/services/api', () => ({
  gameApi: { getUserGames: jest.fn(), getGameHistory: jest.fn(), getGameDetails: jest.fn() },
}));

function queueRecording(
  boardType: BoardType,
  placement: Record<string, unknown> = {},
  movement: Record<string, unknown> = {},
  json = false,
  joined = false
) {
  const timestamp = '2026-01-01T00:00:00Z';
  const game = {
    id: 'sample',
    boardType,
    status: 'completed' as const,
    maxPlayers: 2,
    moveCount: 2,
    createdAt: timestamp,
  };
  jest.mocked(gameApi.getGameDetails).mockResolvedValueOnce({
    ...game,
    updatedAt: timestamp,
    isRated: false,
    allowSpectators: true,
    players: [{ id: 'p1', username: 'First', rating: 1500 }],
  });
  const actor = { playerId: 'p1', playerName: 'First', timestamp };
  const hex = boardType.startsWith('hex');
  const from = hex ? { x: 0, y: 0, z: 0 } : { x: 0, y: 0 };
  const to = hex ? { x: 0, y: 1, z: -1 } : { x: 1, y: 0 };
  const data = (move: Record<string, unknown>) =>
    json ? (JSON.stringify(move) as unknown as Record<string, unknown>) : move;
  jest.mocked(gameApi.getGameHistory).mockResolvedValueOnce({
    gameId: game.id,
    totalMoves: 2,
    ...(joined && { rulesOptions: { swapRuleEnabled: false, boardEdges: 'joined' as const } }),
    moves: [
      {
        ...actor,
        moveNumber: 1,
        moveType: 'place_ring',
        moveData: data({
          type: 'place_ring',
          player: 1,
          to: from,
          placementCount: 1,
          ...placement,
        }),
      },
      {
        ...actor,
        moveNumber: 2,
        moveType: 'move_stack',
        moveData: data({ type: 'move_stack', player: 1, from, to, ...movement }),
      },
    ],
  });
  return game;
}

async function clickGameRow(id: string) {
  const row = await screen.findByText(id);
  // Flush the resolved reads and first replay render before checking the timeline.
  await act(async () => {
    fireEvent.click(row);
  });
}

async function selectRecording(...args: Parameters<typeof queueRecording>) {
  const game = queueRecording(...args);
  jest.mocked(gameApi.getUserGames).mockResolvedValueOnce({
    games: [{ ...game, playerCount: 2 }],
    pagination: { total: 1, limit: 100, offset: 0, hasMore: false },
  });
  render(
    <ReplayPanel
      onStateChange={jest.fn()}
      onReplayModeChange={jest.fn()}
      onForkFromPosition={jest.fn()}
      defaultCollapsed={false}
    />
  );
  await clickGameRow(game.id);
}

async function openReplay(...args: Parameters<typeof queueRecording>) {
  await selectRecording(...args);
  return screen.getByTitle(/^Move 2:/);
}

// The sandbox board counts square ranks from the bottom. Hex files follow the r axis.
it.each([
  ['square8', 'a8', 'b8'],
  ['square19', 'a19', 'b19'],
  ['hex8', 'e5', 'f5'],
  ['hexagonal', 'm13', 'n13'],
] as const)(
  'identifies the same cells on the %s replay board, timeline and move card',
  async (boardType, start, end) => {
    const movement = await openReplay(boardType);
    expect(movement).toHaveTextContent(start);
    expect(movement).toHaveTextContent(end);
    expect(screen.getByText(start)).toBeVisible();
    expect(screen.getByText(end)).toBeVisible();

    const placement = screen.getByTitle(/^Move 1:/);
    fireEvent.click(placement);
    expect(placement).toHaveTextContent(start);
    expect(screen.getByText(start)).toBeVisible();
    expect(screen.queryByText(end)).not.toBeInTheDocument();
  }
);

describe.each(['object', 'JSON text'])('think time in %s history', (encoding) => {
  it.each([
    [{ thinkTimeMs: 0, thinkTime: 45 }, '0ms', {}],
    [{ thinkTime: 75 }, '75ms', { thinkTimeMs: '13', thinkTime: 50 }],
    [{ thinkTimeMs: null, thinkTime: 35 }, '35ms', { thinkTimeMs: -1 }],
    [{ thinkTimeMs: 41 }, '41ms', { thinkTime: null }],
  ] as const)(
    'distinguishes %j from an unmeasured move when seeking',
    async (measured, label, unknownTime) => {
      const movement = await openReplay('square8', measured, unknownTime, encoding === 'JSON text');
      expect(screen.queryByText(/^-?\d+ms$/)).toBeNull();
      fireEvent.click(screen.getByTitle(/^Move 1:/));
      expect(screen.getByText(label)).toBeVisible();
      fireEvent.click(movement);
      expect(screen.queryByText(/^-?\d+ms$/)).toBeNull();
    }
  );
});

it.each([
  [-1, 'h8', false],
  [1, 'b8', true],
] as const)(
  'identifies the recorded joined route on the selected replay card (%i)',
  async (x, via, json) => {
    await openReplay('square8', {}, { to: { x: 4, y: 0 }, direction: { x, y: 0 } }, json, true);
    expect(screen.getByText('a8')).toBeVisible();
    expect(screen.getByText('e8')).toBeVisible();
    expect(screen.getByText('via ' + via)).toBeVisible();
    fireEvent.click(screen.getByTitle(/^Move 1:/));
    expect(screen.queryByText(/^via /)).toBeNull();
  }
);

it.each([
  [
    'hex8',
    { to: { x: 0, y: 0 } },
    {},
    'Cannot replay move 1. The recorded placement has invalid coordinates.',
  ],
  [
    'hexagonal',
    {},
    { to: { x: 0, y: 1 } },
    'Cannot replay move 2. The recorded movement has invalid coordinates.',
  ],
] as const)(
  'explains a rejected recording on %s and lets the player reopen the corrected game',
  async (board, placement, movement, reason) => {
    await selectRecording(board, placement, movement);
    const alert = screen.getByRole('alert');
    expect(alert).toHaveTextContent(reason);
    expect(alert).not.toHaveTextContent(/FSM|errorCode|phase=/);
    expect(screen.queryByTitle(/^Move 1:/)).toBeNull();
    queueRecording(board);
    await clickGameRow('sample');
    expect(screen.getByTitle(/^Move 2:/)).toBeInTheDocument();
    expect(screen.queryByRole('alert')).toBeNull();
    fireEvent.click(screen.getByTitle(/^Move 1:/));
    expect(screen.getByText(board === 'hex8' ? 'e5' : 'm13')).toBeVisible();
  }
);
