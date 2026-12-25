import '@testing-library/jest-dom';
import { fireEvent, render, screen, within } from '@testing-library/react';
import { GuestReplays } from '../../../src/client/components/GuestReplays';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import {
  getGuestGame,
  listGuestGames,
  type LocalGameRecord,
} from '../../../src/client/services/LocalGameStorage';

jest.mock('../../../src/client/services/LocalGameStorage', () => ({
  getGuestGame: jest.fn(),
  listGuestGames: jest.fn(),
}));

async function timeoutSave(
  boardType: 'square8' | 'hex8',
  afterTurn = false
): Promise<LocalGameRecord> {
  const engine = new ClientSandboxEngine({
    config: { boardType, numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler: {
      requestChoice: async () => {
        throw new Error('No action should be requested');
      },
    },
  });
  const initialState = engine.getGameState();
  if (afterTurn) {
    const cell = (y: number) => (boardType === 'hex8' ? { x: 0, y, z: -y } : { x: 0, y });
    await engine.handleHumanCellClick(cell(0));
    await engine.handleHumanCellClick(cell(1));
    expect(engine.getGameState().currentPlayer).toBe(2);
  }
  expect(engine.forfeitOnTime(afterTurn ? 2 : 1)).toBe(true);
  const finalState = engine.getGameState();
  return {
    id: 'guest-timeout',
    initialState,
    finalState,
    moves: finalState.moveHistory,
    synced: false,
    createdAt: new Date(0).toISOString(),
    metadata: {
      gameId: initialState.id,
      boardType,
      playerTypes: ['human', 'human'],
      numPlayers: 2,
      localOnly: true,
      source: 'sandbox',
      victoryReason: 'timeout',
      winnerPlayerNumber: afterTurn ? 1 : 2,
    },
  };
}

async function openSave(saved: LocalGameRecord) {
  jest.mocked(listGuestGames).mockResolvedValue([
    {
      id: saved.id,
      boardType: saved.metadata.boardType,
      numPlayers: saved.metadata.numPlayers,
      totalMoves: saved.moves.length,
      createdAt: saved.createdAt,
    },
  ]);
  jest.mocked(getGuestGame).mockResolvedValue(saved);
  render(<GuestReplays />);
  fireEvent.click(screen.getByRole('button', { name: 'Saved on this device' }));
  const name = new RegExp(`\\b${saved.moves.length} (?:moves?|actions?)`, 'i');
  fireEvent.click(await screen.findByRole('button', { name }));
  expect(getGuestGame).toHaveBeenCalledWith(saved.id);
}

describe('a saved guest game that ended on time', () => {
  beforeEach(() => jest.clearAllMocks());

  it.each([
    ['square8', 64],
    ['hex8', 61],
  ] as const)('opens the %s board and returns to saves', async (type, spaces) => {
    await openSave(await timeoutSave(type));
    const grid = await screen.findByRole('grid');
    expect(within(grid).getAllByRole('button')).toHaveLength(spaces);
    expect(screen.getByTestId('review-step')).toBeVisible();
    expect(screen.getByTestId('review-step')).toHaveTextContent(
      'Player 1 ran out of time before the first move. Player 2 won.'
    );
    expect(screen.queryByRole('slider')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Step forward' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Back to saves' }));
    expect(await screen.findByRole('button', { name: /0 (?:moves|actions)/i })).toBeVisible();
    expect(screen.queryByRole('grid')).not.toBeInTheDocument();
    expect(getGuestGame).toHaveBeenCalledTimes(1);
  });

  it.each(['square8', 'hex8'] as const)(
    'explains the clock only at the end on %s',
    async (type) => {
      const saved = await timeoutSave(type, true);
      await openSave(saved);
      const caption = await screen.findByTestId('review-step');
      expect(caption).toBeVisible();
      expect(caption).toHaveTextContent('The board before the first move.');
      fireEvent.click(screen.getByRole('button', { name: 'Jump to end' }));
      expect(caption).toHaveTextContent(
        /^Player 1 .+\. Player 2 ran out of time\. Player 1 won\.$/
      );
      fireEvent.click(screen.getByRole('button', { name: 'Step back' }));
      expect(caption).not.toHaveTextContent(/ran out of time|won/);
      expect(saved.finalState.moveHistory.some((move) => move.type === 'timeout')).toBe(false);
    }
  );

  it('keeps the board hidden when the saved winner disagrees', async () => {
    const saved = await timeoutSave('hex8');
    await openSave({ ...saved, metadata: { ...saved.metadata, winnerPlayerNumber: 1 } });
    expect(await screen.findByRole('alert')).toBeVisible();
    expect(screen.queryByRole('grid')).not.toBeInTheDocument();
  });
});
