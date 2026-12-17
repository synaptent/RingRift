/**
 * Victory progress in the HUD view model (survey item D6).
 *
 * The HUD must show each player's progress toward the game's real victory
 * targets: GameState.victoryThreshold for ring elimination (RR-CANON-R061)
 * and territoryVictoryMinimum for territory (RR-CANON-R062-v2).
 */
import React from 'react';
import { render, screen } from '@testing-library/react';
import '@testing-library/jest-dom';
import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import { GameHUD } from '../../../src/client/components/GameHUD';
import { createInitialGameState } from '../../../src/shared/engine/initialState';
import type { GameState, Player } from '../../../src/shared/types/game';

function makePlayers(n: number): Player[] {
  return Array.from({ length: n }, (_, i) => ({
    id: `p${i + 1}`,
    username: `Player${i + 1}`,
    playerNumber: i + 1,
    type: 'human' as const,
    isReady: true,
    timeRemaining: 600_000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
}

function makeState(numPlayers: number): GameState {
  const state = createInitialGameState(
    `vp-${numPlayers}p`,
    'square8',
    makePlayers(numPlayers),
    { type: 'rapid', initialTime: 600, increment: 0 },
    false
  );
  return { ...state, currentPhase: 'movement' };
}

const hudOptions = {
  connectionStatus: 'connected' as const,
  lastHeartbeatAt: null,
  isSpectator: false,
  currentUserId: 'p1',
};

function withProgress(state: GameState): GameState {
  // Player 2 leads eliminations (6); player 1 owns 9 collapsed territory spaces.
  const collapsedSpaces = new Map<string, number>();
  for (let x = 0; x < 8; x++) collapsedSpaces.set(`${x},0`, 1);
  collapsedSpaces.set('0,1', 1);
  collapsedSpaces.set('7,7', 2);
  return {
    ...state,
    board: { ...state.board, collapsedSpaces },
    players: state.players.map((p) =>
      p.playerNumber === 1
        ? { ...p, eliminatedRings: 2, territorySpaces: 9 }
        : p.playerNumber === 2
          ? { ...p, eliminatedRings: 6, territorySpaces: 1 }
          : p
    ),
  };
}

function progressOf(state: GameState) {
  const progress = toHUDViewModel(state, hudOptions).victoryProgress;
  if (!progress) throw new Error('victoryProgress was not populated');
  return progress;
}

describe('toHUDViewModel victoryProgress', () => {
  it('uses the 2-player square8 targets (18 rings, 33 territory)', () => {
    const vp = progressOf(withProgress(makeState(2)));

    expect(vp.ringElimination.threshold).toBe(18);
    expect(vp.territory.threshold).toBe(33);
    expect(vp.ringElimination.leader).toEqual({
      playerNumber: 2,
      eliminated: 6,
      percentage: 33,
    });
    expect(vp.territory.leader).toEqual({
      playerNumber: 1,
      spaces: 9,
      percentage: 27,
    });
  });

  it('uses the 3-player square8 targets (24 rings, 22 territory), not 18', () => {
    const vp = progressOf(withProgress(makeState(3)));

    expect(vp.ringElimination.threshold).toBe(24);
    expect(vp.territory.threshold).toBe(22);
    expect(vp.ringElimination.leader).toMatchObject({
      playerNumber: 2,
      eliminated: 6,
      percentage: 25,
    });
  });

  it('uses the 4-player square8 ring target of 30', () => {
    const vp = progressOf(makeState(4));

    expect(vp.ringElimination.threshold).toBe(30);
    expect(vp.territory.threshold).toBe(17);
    // No one has progress yet, so there is no leader.
    expect(vp.ringElimination.leader).toBeUndefined();
    expect(vp.territory.leader).toBeUndefined();
  });
});

describe('GameHUD score summary shows the real targets', () => {
  it('shows x/24 rings and x/22 territory in a 3-player game', () => {
    const state = withProgress(makeState(3));
    const vm = toHUDViewModel(state, hudOptions);
    render(<GameHUD viewModel={vm} timeControl={state.timeControl} />);

    const ringChips = screen.getAllByTestId('hud-score-rings').map((el) => el.textContent);
    expect(ringChips).toEqual(['2/24', '6/24', '0/24']);
    const territoryChips = screen.getAllByTestId('hud-score-territory').map((el) => el.textContent);
    expect(territoryChips).toEqual(['9/22', '1/22', '0/22']);

    // Progress panel is populated and names the real targets.
    const progress = screen.getByTestId('hud-victory-progress');
    expect(progress).toHaveTextContent('6/24');
    expect(progress).toHaveTextContent('9/22');
  });
});
