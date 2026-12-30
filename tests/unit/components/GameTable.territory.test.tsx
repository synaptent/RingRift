import '@testing-library/jest-dom';
import { render, screen, within } from '@testing-library/react';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import { GameTable } from '../../../src/client/components/game/GameTable';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { withShownTotals } from '../../../src/client/hooks/useBoardPlayback';
import { IDLE, receive } from '../../../src/client/utils/boardPlayback';
import {
  deserializeGameState,
  serializeGameState,
} from '../../../src/shared/engine/contracts/serialization';
import { evaluateVictory } from '../../../src/shared/engine/aggregates/VictoryAggregate';
import { isPositionOnBoard } from '../../../src/shared/engine/gameNotation';
import { createInitialGameState } from '../../../src/shared/engine/initialState';
import type { GameState } from '../../../src/shared/types/game';
import { addCollapsedSpace, createTestMove, createTestPlayer } from '../../utils/fixtures';

function position(
  scores: number[],
  board: 'square8' | 'hex8' = 'square8',
  rules?: GameState['rulesOptions']
) {
  const state = createInitialGameState(
    'hud',
    board,
    scores.map((_, i) => createTestPlayer(i + 1)),
    { initialTime: 0, increment: 0, type: 'rapid' },
    false,
    undefined,
    rules
  );
  state.gameStatus = 'active';
  const owners = scores.flatMap((count, i) => Array<number>(count).fill(i + 1));
  let used = 0;
  const start = board === 'hex8' ? -4 : 0;
  for (let x = start; x < start + state.board.size && used < owners.length; x++) {
    for (let y = start; y < start + state.board.size && used < owners.length; y++) {
      const cell = board === 'hex8' ? { x, y, z: -x - y } : { x, y };
      if (isPositionOnBoard(cell, board)) addCollapsedSpace(state.board, cell, owners[used++]);
    }
  }
  expect(used).toBe(owners.length);
  state.players.forEach((seat, i) => {
    seat.territorySpaces = scores[i];
  });
  return state;
}

function table(state: ReturnType<typeof position>, shown?: ReturnType<typeof position>) {
  const view = toHUDViewModel(state, {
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
        guide={null}
        tools={null}
      />
    </AccessibilityProvider>
  );
}

function territory(seat: number) {
  return within(screen.getByTestId(`player-panel-${seat}`)).getByText('Territory').parentElement;
}

describe('territory progress on the game table', () => {
  it('requires a strict lead over the other two seats together', () => {
    const level = position([22, 12, 10]);
    expect(evaluateVictory(level).isGameOver).toBe(false);
    const { rerender } = render(table(level));
    expect(territory(1)).toHaveTextContent('22 of 23');
    expect(territory(2)).toHaveTextContent('12 of 33');
    const ahead = position([23, 12, 10]);
    expect(evaluateVictory(ahead)).toMatchObject({ winner: 1, reason: 'territory_control' });
    rerender(table(ahead));
    expect(territory(1)).toHaveTextContent('23 of 23');
  });

  it('needs no lead over the others with the land target', () => {
    const state = position([25, 12, 20], 'square8', { territoryRules: 'land-target' });
    expect(evaluateVictory(state).isGameOver).toBe(false);
    render(table(state));
    expect(territory(1)).toHaveTextContent('25 of 26');
    expect(territory(3)).toHaveTextContent('20 of 26');
    expect(
      evaluateVictory(position([26, 12, 20], 'square8', { territoryRules: 'land-target' }))
    ).toMatchObject({ winner: 1, reason: 'territory_control' });
  });

  it('keeps a departed fourth seat in the combined score on Hex8', () => {
    const state = position([16, 8, 7, 5], 'hex8');
    state.rulesOptions = { departureProtocol: 'play-on-v1' };
    state.moveHistory.push({ ...createTestMove(4), type: 'timeout' });
    state.players[3].ringsInHand = 0;
    expect(evaluateVictory(state).isGameOver).toBe(false);
    render(table(state));
    expect(screen.getByTestId('player-panel-4')).toHaveTextContent('ran out of time');
    expect(territory(1)).toHaveTextContent('16 of 21');
  });

  it('uses the totals on screen during playback and keeps the original minimum', () => {
    const later = position([22, 12, 11]);
    const { rerender } = render(table(later, position([21, 8, 7])));
    expect(territory(1)).toHaveTextContent('21 of 22');
    rerender(table(later));
    expect(territory(1)).toHaveTextContent('22 of 24');
    rerender(table(position([0, 0], 'hex8')));
    expect(territory(1)).toHaveTextContent('0 of 31');
  });

  it('uses the restored board for both the score and the combined target during a move', () => {
    const stored = serializeGameState(position([22, 12, 10]));
    stored.players.forEach((player, i) => {
      player.territorySpaces = [0, 3, 4][i];
    });
    const shown = deserializeGameState(stored);
    const later = position([22, 12, 11]);
    const { rerender } = render(table(later, shown));
    expect(territory(1)).toHaveTextContent('22 of 23');
    expect(territory(2)).toHaveTextContent('12 of 33');
    expect(shown.players.map((seat) => seat.territorySpaces)).toEqual([0, 3, 4]);
    rerender(table(later));
    expect(territory(1)).toHaveTextContent('22 of 24');
  });

  it('includes a departed Hex8 seat in the target even when its saved counter is zero', () => {
    const shown = position([16, 8, 7, 5], 'hex8');
    shown.rulesOptions = { departureProtocol: 'play-on-v1' };
    shown.moveHistory.push({ ...createTestMove(4), type: 'timeout' });
    shown.players[3].ringsInHand = 0;
    shown.players[3].territorySpaces = 0;
    render(table(shown, shown));
    expect(screen.getByTestId('player-panel-4')).toHaveTextContent('ran out of time');
    expect(territory(1)).toHaveTextContent('16 of 21');
  });

  it.each([true, false])('counts a claim when its cells appear, motion %s', (motion) => {
    const before = position([0, 0]);
    const after = position([1, 0]);
    before.players[0].territorySpaces = 6;
    after.players[0].territorySpaces = 0;
    after.moveHistory = [{ ...createTestMove(1), type: 'choose_territory_option' }];
    const options = { motion, rate: 1, isLocal: () => false };
    const playback = receive(receive(IDLE, before, false, options), after, false, options);
    const { rerender } = render(table(after));
    expect(playback.steps.some((step) => step.kind === 'claim')).toBe(true);
    const counts = playback.steps.map(({ state }) => {
      const cells = state.board.collapsedSpaces.size;
      rerender(table(after, state));
      expect(territory(1)).toHaveTextContent(`${cells} of 33`);
      return cells;
    });
    expect(counts).toContain(0);
    expect(counts).toContain(1);
  });
});
