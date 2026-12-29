import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { toEventLogViewModel } from '../../../src/client/adapters/gameViewModels';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { MoveHistory } from '../../../src/client/components/MoveHistory';
import { MoveInfo } from '../../../src/client/components/ReplayPanel/MoveInfo';
import { createHistoryEntry } from '../../../src/shared/engine/historyHelpers';
import {
  getValidMoves,
  processTurn,
} from '../../../src/shared/engine/orchestration/turnOrchestrator';
import { reconstructStateAtMoveWithOptions } from '../../../src/shared/engine/replayHelpers';
import type { GameRecord } from '../../../src/shared/types/gameRecord';
import type { Move } from '../../../src/shared/types/game';
import hosted from '../../fixtures/hosted-recovery-712.json';

const notation = { boardType: 'square8', squareRankFromBottom: true } as const;

// The synthetic game declined at 105. Explore both legal alternatives
// without replacing that recorded action or its following history.
const before = reconstructStateAtMoveWithOptions(hosted as unknown as GameRecord, 104, {
  skipAutoLineProcessing: true,
  skipSingleTerritoryAutoProcess: true,
});
const offers = getValidMoves(before).filter((move) => move.type === 'choose_territory_option');
const pick = (size: number) => {
  const result = offers.find((m) => m.disconnectedRegions?.[0].spaces.length === size);
  if (!result) throw new Error('Missing area of ' + size);
  return result;
};

it.each([
  [6, 'a5'],
  [1, 'h1'],
] as const)('identifies the %i-space area without misreporting the score', async (size, cell) => {
  const move = pick(size);
  const after = processTurn(before, move).nextState;
  expect(move.player).toBe(2);
  const delta = after.players[1].territorySpaces - before.players[1].territorySpaces;
  expect(delta).toBeGreaterThan(size);
  const description = size === 1 ? 'single space ' + cell : size + '-space area containing ' + cell;
  const entry = createHistoryEntry(before, after, move);
  const log = toEventLogViewModel([entry], [], null, notation);
  expect(log.entries[0].text).toContain('P2 chose the ' + description);

  const list = render(
    <MoveHistory boardType="square8" moves={[move]} notationOptions={notation} />
  );
  const row = screen.getByRole('button');
  expect(row).toHaveTextContent(cell);
  expect(row).toHaveTextContent(size === 1 ? '1 space' : '6 spaces');
  expect(row.title).toContain(cell);
  list.unmount();

  render(
    <GameReviewDialog
      load={async () => ({ moves: [move], boardAt: (step) => (step ? after.board : before.board) })}
      nameOf={(seat) => (seat === 2 ? 'Bo' : 'Ari')}
      offline
      onBack={jest.fn()}
    />
  );
  fireEvent.change(await screen.findByLabelText('Move scrubber'), { target: { value: '1' } });
  const caption = await screen.findByTestId('review-step');
  expect(caption).toHaveTextContent('Bo chose the ' + description);
  expect(caption).not.toHaveTextContent(/paid|gave up|point|gained/i);
  const marked = screen
    .getByRole('dialog')
    .querySelectorAll<HTMLButtonElement>('[data-decision-highlight="primary"]');
  for (const cell of Array.from(marked)) expect(cell).toHaveAccessibleName(/Selected area/);
  expect(screen.getAllByLabelText(/Selected area/)).toHaveLength(size);
  const markedCells = Array.from(
    marked,
    (button) => button.dataset.x + ',' + button.dataset.y
  ).sort();
  expect(markedCells).toEqual(
    move.disconnectedRegions?.[0].spaces.map((p) => p.x + ',' + p.y).sort()
  );
  expect(screen.queryByLabelText(/Capture landing|valid move target/i)).toBeNull();
});

it('uses a confirmed member even when the flood fill starts elsewhere, and hides stale anchors', () => {
  const move = pick(6);
  const original = move.disconnectedRegions?.[0];
  if (!original) throw new Error('Missing recorded region');
  const shuffled = {
    ...move,
    disconnectedRegions: [{ ...original, spaces: [...original.spaces].reverse() }],
  };
  const card = (recordedMove: Move) => (
    <MoveInfo
      move={{
        moveNumber: move.moveNumber,
        turnNumber: 3,
        player: move.player,
        moveType: move.type,
        move: { to: move.to },
        phase: 'territory_processing',
        timestamp: null,
        thinkTimeMs: 170,
      }}
      recordedMove={recordedMove}
      moveNumber={move.moveNumber}
      notationOptions={notation}
    />
  );
  const view = render(card(shuffled));
  expect(view.container).toHaveTextContent('P2 chose the 6-space area containing a5');
  expect(view.container).toHaveTextContent('170ms');
  view.rerender(card({ ...move, moveNumber: move.moveNumber + 1 }));
  expect(view.container).not.toHaveTextContent(/a5|6-space/);
  view.rerender(card({ ...move, disconnectedRegions: [] }));
  expect(view.container).not.toHaveTextContent(/a5|6-space/);
});
