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

function openingTimeout(boardType: 'square8' | 'hex8'): LocalGameRecord {
  const engine = new ClientSandboxEngine({
    config: { boardType, numPlayers: 2, playerKinds: ['human', 'human'] },
    interactionHandler: {
      requestChoice: async () => {
        throw new Error('No action should be requested');
      },
    },
  });
  const initialState = engine.getGameState();
  expect(engine.forfeitOnTime(1)).toBe(true);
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
      winnerPlayerNumber: 2,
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
  fireEvent.click(await screen.findByRole('button', { name: /0 (?:moves|actions)/i }));
  expect(getGuestGame).toHaveBeenCalledWith(saved.id);
}

describe('a saved guest game that ended before the first move', () => {
  beforeEach(() => jest.clearAllMocks());

  it.each([
    ['square8', 64],
    ['hex8', 61],
  ] as const)('opens the %s board and returns to saves', async (type, spaces) => {
    await openSave(openingTimeout(type));
    const grid = await screen.findByRole('grid');
    expect(within(grid).getAllByRole('button')).toHaveLength(spaces);
    expect(screen.getByTestId('review-step')).toBeVisible();
    expect(screen.queryByRole('slider')).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Step forward' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Back to saves' }));
    expect(await screen.findByRole('button', { name: /0 (?:moves|actions)/i })).toBeVisible();
    expect(screen.queryByRole('grid')).not.toBeInTheDocument();
    expect(getGuestGame).toHaveBeenCalledTimes(1);
  });

  it('keeps the board hidden when the saved winner disagrees', async () => {
    const saved = openingTimeout('hex8');
    await openSave({ ...saved, metadata: { ...saved.metadata, winnerPlayerNumber: 1 } });
    expect(await screen.findByRole('alert')).toBeVisible();
    expect(screen.queryByRole('grid')).not.toBeInTheDocument();
  });
});
