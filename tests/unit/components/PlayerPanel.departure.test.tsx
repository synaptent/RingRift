import '@testing-library/jest-dom';
import { render, screen } from '@testing-library/react';
import { PlayerPanel } from '../../../src/client/components/game/PlayerPanel';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import type { Move } from '../../../src/shared/types/game';
import { createTestGameState, createTestPlayer } from '../../utils/fixtures';

/** The panel of player 1 in a game of three after the given last step. */
function show(type: Move['type'], playsOn = true) {
  const game = createTestGameState({
    players: [1, 2, 3].map((n) => createTestPlayer(n)),
    currentPlayer: 2,
    moveHistory: [{ id: 'm', type, player: 1, to: { x: 0, y: 0 } } as Move],
    ...(playsOn && { rulesOptions: { departureProtocol: 'play-on-v1' as const } }),
  });
  const [player] = toHUDViewModel(game, {
    connectionStatus: 'connected',
    lastHeartbeatAt: null,
    isSpectator: false,
  }).players;
  render(
    <AccessibilityProvider>
      <PlayerPanel player={player} ringGoal={24} territoryGoal={22} />
    </AccessibilityProvider>
  );
  return screen.getByTestId('player-panel-1');
}

describe('panel of a player who left', () => {
  it.each([
    ['resign', 'left the game'],
    ['timeout', 'ran out of time'],
  ] as const)('says so and stops showing a clock (%s)', (type, text) => {
    const panel = show(type);
    expect(panel).toHaveTextContent(text);
    expect(panel).not.toHaveTextContent('to place');
    expect(screen.queryByRole('timer')).toBeNull();
  });

  it('is unchanged for a player who is still there', () => {
    expect(show('place_ring')).toHaveTextContent('to place');
    expect(screen.getByRole('timer')).toBeInTheDocument();
  });

  it('is unchanged in a game that ends when somebody leaves', () => {
    expect(show('resign', false)).toHaveTextContent('to place');
  });
});
