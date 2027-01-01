import '@testing-library/jest-dom';
import { act, fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { toSandboxVictoryViewModel } from '../../../src/client/components/sandbox/lastTurnScore';
import {
  ClientSandboxEngine,
  type SandboxInteractionHandler,
} from '../../../src/client/sandbox/ClientSandboxEngine';
import { getSerializedState } from '../../../src/client/sandbox/sandboxStateManager';
import { loadSandboxReview } from '../../../src/client/services/gameReview';
import { rulesForNewGame } from '../../../src/shared/engine/standardRules';
import { positionToString } from '../../../src/shared/types/game';
import { addMarker, addStack } from '../../utils/fixtures';

async function finish(boardType: 'square8' | 'hex8') {
  const handler: SandboxInteractionHandler = {
    async requestChoice(choice) {
      return {
        choiceId: choice.id,
        playerNumber: choice.playerNumber,
        choiceType: choice.type,
        selectedOption: choice.options[0],
      };
    },
  };
  const game = new ClientSandboxEngine({
    config: {
      boardType,
      numPlayers: 2,
      playerKinds: ['human', 'human'],
      rulesOptions: rulesForNewGame(boardType, 2),
    },
    interactionHandler: handler,
  });
  // Leave a one-cell gap in a wall of three claimed spaces and four markers.
  const cell = (x: number, y: number) =>
    boardType === 'hex8' ? { x: x - 4, y: y - 4, z: 8 - x - y } : { x, y };
  const start = game.getGameState();
  for (const x of [3, 4, 5]) start.board.collapsedSpaces.set(positionToString(cell(x, 5)), 1);
  start.players[0].territorySpaces = 3;
  for (const x of [0, 1, 6, 7]) addMarker(start.board, cell(x, 5), 1);
  addStack(start.board, cell(0, 7), 1);
  addStack(start.board, cell(4, 7), 2);
  for (const player of start.players) player.ringsInHand--;
  game.initFromSerializedState(getSerializedState(start), ['human', 'human'], handler);

  expect(await game.tryPlaceRings(cell(2, 5), 1)).toBe(true);
  await game.handleHumanCellClick(cell(2, 6));
  expect(game.getVictoryResult()?.reason).toBe('territory_control');
  return game;
}

it.each([
  ['square8', 48, 45],
  ['hex8', 43, 40],
] as const)(
  'explains the whole %s territory turn in the result and final review step',
  async (boardType, total, gain) => {
    const game = await finish(boardType);
    const end = game.getGameState();
    const result = game.getVictoryResult();
    const at = (step: number) => game.getStateAtMoveIndex(step);
    // The claim already counts before the last action, which pays a ring.
    expect(end.moveHistory.at(-1)?.type).toBe('eliminate_rings_from_stack');
    expect(at(end.moveHistory.length - 1)?.board.collapsedSpaces.size).toBe(total);
    const text = `The winning turn added ${gain} spaces (3 to ${total}).`;
    const view = toSandboxVictoryViewModel(result, end, { you: 1 }, game);
    expect(view?.description).toContain(text);
    const review = await loadSandboxReview(end, at, result);
    await act(async () => {
      render(<GameReviewDialog load={async () => review} onBack={jest.fn()} />);
    });
    const step = screen.getByTestId('review-step');
    fireEvent.click(screen.getByRole('button', { name: 'Jump to end' }));
    expect(step).toHaveTextContent(text);
    fireEvent.click(screen.getByRole('button', { name: 'Step back' }));
    expect(step).not.toHaveTextContent(text);
  }
);

it('omits the gain if the opening or claimed spaces cannot be verified', async () => {
  const game = await finish('square8');
  const end = game.getGameState();
  const result = game.getVictoryResult();
  const start = game.getStateAtMoveIndex(0);
  if (!start || !result) throw new Error('Expected an opening and result');
  const description = () =>
    toSandboxVictoryViewModel(result, end, { you: 1 }, { getStateAtMoveIndex: () => start })
      ?.description;
  expect(toSandboxVictoryViewModel(result, end, { you: 1 }, null)?.description).not.toContain(
    'winning turn'
  );
  const inconsistent = {
    ...result,
    finalScore: { ...result.finalScore, territorySpaces: { 1: 47, 2: 0 } },
  };
  expect(toSandboxVictoryViewModel(inconsistent, end, { you: 1 }, game)?.description).not.toContain(
    'winning turn'
  );
  start.currentPhase = 'movement';
  expect(description()).not.toContain('winning turn');
  start.currentPhase = 'ring_placement';
  start.players[0].territorySpaces = 2;
  expect(description()).not.toContain('winning turn');
  start.players[0].territorySpaces = 3;
  // The same number of claimed spaces in the wrong places is not the opening.
  start.board.collapsedSpaces.delete('3,5');
  start.board.collapsedSpaces.set('0,7', 1);
  expect(description()).not.toContain('winning turn');
});
