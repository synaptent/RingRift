import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { GameTable } from '../../../src/client/components/game/GameTable';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import { withShownTotals } from '../../../src/client/hooks/useBoardPlayback';
import { IDLE, receive } from '../../../src/client/utils/boardPlayback';
import type { GameState, Move } from '../../../src/shared/types/game';
import { createTestBoard, createTestGameState, createTestPlayer } from '../../utils/fixtures';

const claim = { type: 'choose_territory_option', player: 1, to: { x: 5, y: 5 } } as Move;
function position(points?: number[], paid = false): GameState {
  const board = createTestBoard('square8');
  if (paid) board.collapsedSpaces.set('5,5', 1);
  else
    board.stacks.set('5,5', {
      position: { x: 5, y: 5 },
      rings: [2],
      stackHeight: 1,
      capHeight: 1,
      controllingPlayer: 2,
    });
  return {
    ...createTestGameState({
      id: 'game',
      board,
      players: [
        createTestPlayer(1, { eliminatedRings: paid ? 1 : 0, territorySpaces: paid ? 1 : 0 }),
        createTestPlayer(2),
      ],
    }),
    gameStatus: 'active',
    currentPhase: 'territory_processing',
    currentPlayer: 1,
    rulesOptions: { scoring: 'multiplier', pointsTarget: 48 },
    moveHistory: paid ? [claim] : [],
    ...(points && { turnPoints: { points, ringsAtTurnStart: 0 } }),
  };
}
function table(live: GameState, shown?: GameState) {
  const view = toHUDViewModel(live, {
    connectionStatus: 'connected',
    lastHeartbeatAt: null,
    isSpectator: true,
  });
  return (
    <AccessibilityProvider>
      <GameTable
        viewModel={shown ? withShownTotals(view, shown) : view}
        nearPlayer={1}
        board={null}
        tools={null}
        guide={null}
      />
    </AccessibilityProvider>
  );
}
const panel = () => screen.getByTestId('player-panel-1');
it('shows the earlier score by seat during a queued move without changing the live panel', () => {
  const live = position([15, 2], true);
  const shown = position([2, 9]);
  shown.players.reverse();
  const { rerender } = render(table(live, shown));
  expect(panel()).toHaveTextContent('Points9 of 48');
  rerender(table(live));
  expect(panel()).toHaveTextContent('Points15 of 48');
});
it('shows zero during the very first move even if the latest message contains points', () => {
  render(table(position([2, 0], true), position()));
  expect(panel()).toHaveTextContent('Points0 of 48');
});
it('distinguishes an incomplete midgame update from a genuine zero on reconnect', () => {
  const { rerender } = render(table(position([8], true)));
  expect(panel()).toHaveTextContent(/PointsUnavailable/);
  rerender(table(position([0, 5], true)));
  expect(panel()).toHaveTextContent('Points0 of 48');
});
it.each([true, false])(
  'waits for the claim and payment before updating points with motion %s',
  (motion) => {
    const options = { motion, rate: 1, isLocal: () => true };
    const before = position([9, 2]);
    const after = position([15, 2], true);
    const playback = receive(receive(IDLE, before, false, options), after, false, options);
    const kinds = playback.steps.map((step) => step.kind);
    expect(kinds).toContain('claim');
    if (motion) expect(kinds).toContain('leave');
    const { rerender } = render(table(after, before));
    for (const { state } of playback.steps.slice(0, -1)) {
      expect(state.turnPoints?.points).toEqual([9, 2]);
      rerender(table(after, state));
      expect(panel()).toHaveTextContent('Points9 of 48');
    }
    rerender(table(after, playback.steps[playback.steps.length - 1].state));
    expect(panel()).toHaveTextContent('Points15 of 48');
    expect(before.turnPoints?.points).toEqual([9, 2]);
    expect(after.turnPoints?.points).toEqual([15, 2]);
  }
);

it('does not give away a winning score while the stack is moving', () => {
  const before = position([47, 2]);
  const after = position([48, 2], true);
  const from = { x: 2, y: 5 },
    to = { x: 5, y: 5 };
  before.board.stacks.clear();
  before.board.stacks.set('2,5', {
    position: from,
    rings: [1, 1],
    stackHeight: 2,
    capHeight: 2,
    controllingPlayer: 1,
  });
  before.board.markers.set('5,5', { position: to, player: 1, type: 'regular' });
  after.board.stacks.set('5,5', {
    position: to,
    rings: [1],
    stackHeight: 1,
    capHeight: 1,
    controllingPlayer: 1,
  });
  after.moveHistory = [{ type: 'move_stack', player: 1, from, to } as Move];
  after.gameStatus = 'completed';
  after.winner = 1;
  const options = { motion: true, rate: 1, isLocal: () => false };
  const playback = receive(receive(IDLE, before, false, options), after, true, options);
  const [first] = playback.steps;
  expect(first.kind).toBe('slide');
  const { rerender } = render(table(after, first.state));
  expect(panel()).toHaveTextContent('Points47 of 48');
  rerender(table(after));
  expect(panel()).toHaveTextContent('Points48 of 48');
});

it('does not announce a zero when the reconnected board already contains a claim', () => {
  const recovered = position(undefined, true);
  recovered.moveHistory = [];
  recovered.players[0].eliminatedRings = 0;
  recovered.players[0].territorySpaces = 0;
  const { rerender } = render(table(recovered));
  expect(panel()).toHaveTextContent('PointsUnavailable');
  const updated = { ...recovered, turnPoints: { points: [0, 8], ringsAtTurnStart: 0 } };
  rerender(table(updated, recovered));
  expect(panel()).toHaveTextContent('PointsUnavailable');
  rerender(table(updated));
  expect(panel()).toHaveTextContent('Points0 of 48');
});

it('keeps restored player panels visible through a missing action and a corrected seat order', () => {
  const state = position();
  Object.assign(state, { history: [{ moveNumber: 1, actor: 1 }] });
  const { rerender } = render(table(state));
  expect(panel()).toHaveTextContent('PointsUnavailable');
  const restored = position([2, 9], true);
  restored.players.reverse();
  rerender(table(restored));
  expect(panel()).toHaveTextContent('Points9 of 48');
  expect(screen.getByTestId('player-panel-2')).toHaveTextContent('Points2 of 48');
});
