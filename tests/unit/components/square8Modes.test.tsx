import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { RulesModePicker } from '../../../src/client/components/RulesModePicker';
import { VictoryModal } from '../../../src/client/components/VictoryModal';
import { PlayerPanel } from '../../../src/client/components/game/PlayerPanel';
import { WaysToWin } from '../../../src/client/components/game/WaysToWin';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import {
  computeVictoryProgress,
  toHUDViewModel,
  toVictoryViewModel,
} from '../../../src/client/adapters/gameViewModels';
import type { SandboxOpponents } from '../../../src/client/utils/aiOpponent';
import { describeGameResult } from '../../../src/client/utils/gameResultText';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { square8ModeRules, type Square8ModeId } from '../../../src/shared/engine/square8Modes';
import type { GameState } from '../../../src/shared/types/game';

const newGame = (mode?: Square8ModeId) => {
  const rules = square8ModeRules(mode, 'square8', 2);
  return new ClientSandboxEngine({
    config: {
      boardType: 'square8',
      numPlayers: 2,
      playerKinds: ['human', 'human'],
      ...(rules && { rulesOptions: rules }),
    },
    interactionHandler: { requestChoice: jest.fn() },
  }).getGameState();
};

const withPoints = (points: number[]): GameState => ({
  ...newGame('points'),
  turnPoints: { points, ringsAtTurnStart: 0 },
});

describe('practice games with optional Square8 rules', () => {
  it('start with the rings and options of the mode', () => {
    const game = newGame('points');
    expect(game.players.map((p) => p.ringsInHand)).toEqual([24, 24]);
    expect(game.rulesOptions).toMatchObject({
      scoring: 'multiplier',
      pointsTarget: 40,
      territoryClaim: 'keep-a-stack',
    });
  });

  it('leave a game with the normal rules as it was', () => {
    const game = newGame();
    expect(game.players.map((p) => p.ringsInHand)).toEqual([18, 18]);
    expect(game.rulesOptions).toEqual({ swapRuleEnabled: false });
    expect(computeVictoryProgress(game)).not.toHaveProperty('points');
  });

  it('show points instead of rings out', () => {
    const game = withPoints([12, 5]);
    const hud = toHUDViewModel(game, {
      connectionStatus: 'connected',
      lastHeartbeatAt: null,
      isSpectator: false,
    });
    expect(hud.victoryProgress?.points).toEqual({ threshold: 40 });
    render(
      <AccessibilityProvider>
        <PlayerPanel player={hud.players[0]} ringGoal={24} pointsGoal={40} territoryGoal={33} />
        <WaysToWin ringGoal={24} pointsGoal={40} territoryGoal={33} />
      </AccessibilityProvider>
    );
    expect(screen.getByTestId('player-panel-1')).toHaveTextContent('Points12 of 40');
    expect(screen.queryByText('Rings out')).toBeNull();
    expect(screen.getByText(/^Score 40 points\./)).toBeInTheDocument();
  });

  it('name points as the reason for a win', () => {
    const score = { 1: 0, 2: 0 };
    const text = describeGameResult({
      result: {
        reason: 'ring_elimination',
        winner: 1,
        finalScore: { ringsEliminated: score, territorySpaces: score, ringsRemaining: score },
      },
      players: [1, 2].map((playerNumber) => ({ playerNumber, username: `Player ${playerNumber}` })),
      gameState: withPoints([42, 9]),
    });
    expect(text.reason).toBe('Player 1 scored 42 points. The first to 40 wins.');
    expect(text.decidedBy).toBe('points');
  });

  it('show points in the final table', () => {
    const score = { 1: 8, 2: 3 };
    const game: GameState = { ...withPoints([42, 9]), gameStatus: 'completed', winner: 1 };
    const model = toVictoryViewModel(
      {
        reason: 'ring_elimination',
        winner: 1,
        finalScore: { ringsEliminated: score, territorySpaces: score, ringsRemaining: score },
      },
      game.players,
      game
    );
    render(
      <AccessibilityProvider>
        <VictoryModal isOpen viewModel={model} onClose={jest.fn()} onReturnToLobby={jest.fn()} />
      </AccessibilityProvider>
    );
    const table = screen.getByRole('table', { name: 'Final scores' });
    expect(table).toHaveTextContent('Points40 wins');
    expect(table).toHaveTextContent('Player 1 (winner)428');
    expect(table).not.toHaveTextContent('Rings out');
  });

  it('can be picked and explain themselves', () => {
    const onChange = jest.fn();
    const { rerender } = render(<RulesModePicker value={undefined} onChange={onChange} />);
    expect(screen.queryByText(/40 points win/)).toBeNull();
    fireEvent.click(screen.getByRole('radio', { name: /^Points Trial/ }));
    expect(onChange).toHaveBeenCalledWith('points');
    rerender(<RulesModePicker value="points" onChange={onChange} />);
    expect(screen.getByText(/40 points win/)).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText(/^Normal rules/));
    expect(onChange).toHaveBeenLastCalledWith(undefined);
  });
});

describe('trial rules stay on the practice board', () => {
  it('never lets the AI service play a loaded trial position', () => {
    const localOnly = (rules: GameState['rulesOptions']) => {
      const engine = new ClientSandboxEngine({
        config: {
          boardType: 'square8',
          numPlayers: 2,
          playerKinds: ['human', 'ai'],
          ...(rules && { rulesOptions: rules }),
        },
        interactionHandler: { requestChoice: jest.fn() },
      });
      engine.configureOpponents(false);
      const { opponents } = engine as unknown as { opponents: SandboxOpponents };
      return opponents.localAfterMove('any') === 0;
    };
    expect(localOnly(square8ModeRules('points', 'square8', 2))).toBe(true);
    expect(localOnly({ boardEdges: 'joined' })).toBe(true);
    expect(localOnly(undefined)).toBe(false);
  });

  it.each([
    ['points', /trial rules, so it cannot be written/],
    [undefined, null],
  ] as const)('writes no notation for mode %s only if it is a trial', async (mode, message) => {
    const game = newGame(mode);
    const load = async () => ({ moves: [], stateAt: () => game, boardAt: () => game.board });
    render(
      <AccessibilityProvider>
        <GameReviewDialog load={load} onBack={jest.fn()} />
      </AccessibilityProvider>
    );
    fireEvent.click(await screen.findByRole('button', { name: 'Export notation' }));
    if (message) {
      expect(screen.getByText(message)).toBeInTheDocument();
      expect(screen.queryByTestId('review-notation-text')).toBeNull();
    } else {
      expect(screen.getByTestId('review-notation-text')).toBeInTheDocument();
    }
  });
});
