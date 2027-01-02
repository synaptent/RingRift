import '@testing-library/jest-dom';
import { fireEvent, render, screen } from '@testing-library/react';
import { GameReviewDialog } from '../../../src/client/components/GameReviewDialog';
import { RulesPicker, rulesName } from '../../../src/client/components/RulesPicker';
import { VictoryModal } from '../../../src/client/components/VictoryModal';
import { PlayerPanel } from '../../../src/client/components/game/PlayerPanel';
import { WaysToWin } from '../../../src/client/components/game/WaysToWin';
import { AccessibilityProvider } from '../../../src/client/contexts/AccessibilityContext';
import {
  computeVictoryProgress,
  toHUDViewModel,
  toVictoryViewModel,
} from '../../../src/client/adapters/gameViewModels';
import { getClientEnv } from '../../../src/client/utils/clientEnv';
import type { SandboxOpponents } from '../../../src/client/utils/aiOpponent';
import { describeGameResult } from '../../../src/client/utils/gameResultText';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { rulesForNewGame, type RulesChoice } from '../../../src/shared/engine/standardRules';
import type { GameState } from '../../../src/shared/types/game';

const newGame = (choice?: RulesChoice) => {
  const rules = rulesForNewGame('square8', 2, choice);
  return new ClientSandboxEngine({
    config: {
      boardType: 'square8',
      numPlayers: 2,
      playerKinds: ['human', 'human'],
      rulesOptions: rules,
    },
    interactionHandler: { requestChoice: jest.fn() },
  }).getGameState();
};

const withPoints = (points: number[]): GameState => ({
  ...newGame(),
  turnPoints: { points, ringsAtTurnStart: 0 },
});

describe('practice games with the standard rules', () => {
  it('start with the rings and options of the board', () => {
    const game = newGame();
    expect(game.players.map((p) => p.ringsInHand)).toEqual([24, 24]);
    expect(game.rulesOptions).toMatchObject({
      scoring: 'multiplier',
      pointsTarget: 72,
      territoryClaim: 'keep-a-stack',
      leaveRing: 'either',
    });
  });

  it('leave a classic game as it was', () => {
    const game = newGame({ classic: true });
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
    expect(hud.victoryProgress?.points).toEqual({ threshold: 72 });
    render(
      <AccessibilityProvider>
        <PlayerPanel player={hud.players[0]} ringGoal={24} pointsGoal={72} territoryGoal={33} />
        <WaysToWin ringGoal={24} pointsGoal={72} territoryGoal={33} />
      </AccessibilityProvider>
    );
    expect(screen.getByTestId('player-panel-1')).toHaveTextContent('Points12 of 72');
    expect(screen.queryByText('Rings out')).toBeNull();
    expect(screen.getByText(/^Score 72 points\./)).toBeInTheDocument();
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
      gameState: withPoints([75, 9]),
    });
    expect(text.reason).toBe('Player 1 scored 75 points. The first to 72 wins.');
    expect(text.decidedBy).toBe('points');
  });

  it('show points in the final table', () => {
    const score = { 1: 8, 2: 3 };
    const game: GameState = { ...withPoints([75, 9]), gameStatus: 'completed', winner: 1 };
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
    expect(table).toHaveTextContent('Points72 wins');
    expect(table).toHaveTextContent('Player 1 (winner)758');
    expect(table).not.toHaveTextContent('Rings out');
  });

  it('can be changed and explain themselves', () => {
    const onChange = jest.fn();
    const picker = (value?: RulesChoice, boardType: GameState['boardType'] = 'square8') => (
      <RulesPicker boardType={boardType} numPlayers={2} value={value} onChange={onChange} />
    );
    const { rerender } = render(picker());
    expect(screen.getByText(/72 points win/)).toBeInTheDocument();
    expect(screen.getByText(/moves or jumps, it may leave its top or/)).toBeInTheDocument();
    expect(screen.getByText(/cannot be jumped again in the same turn/)).toBeInTheDocument();
    fireEvent.click(screen.getByLabelText(/^Starter/));
    expect(onChange).toHaveBeenLastCalledWith({ leaveRing: false });
    rerender(picker({ leaveRing: false }));
    expect(screen.getByLabelText(/^Starter/)).toBeChecked();
    expect(screen.getByText(/48 points win/)).toBeInTheDocument();
    expect(screen.queryByText(/may leave its top or/)).toBeNull();
    expect(screen.queryByText(/real move/)).toBeNull();
    fireEvent.click(screen.getByLabelText(/^Standard/));
    expect(onChange).toHaveBeenLastCalledWith({});
    fireEvent.click(screen.getByLabelText(/^Sudden death/));
    expect(onChange).toHaveBeenLastCalledWith({ claim: 'last-stack' });
    rerender(picker({ claim: 'last-stack' }));
    expect(screen.getByText(/48 points win/)).toBeInTheDocument();
    expect(screen.queryByText(/may leave its top or/)).toBeNull();
    rerender(picker());
    fireEvent.click(screen.getByLabelText(/^Joined sidesLeft/));
    expect(onChange).toHaveBeenLastCalledWith({ edges: 'sides' });
    fireEvent.click(screen.getByLabelText(/^Classic/));
    expect(onChange).toHaveBeenLastCalledWith({ classic: true });
    rerender(picker({ edges: 'sides' }));
    expect(screen.getByText(/54 points win/)).toBeInTheDocument();
    expect(screen.getByText(/cannot be jumped again in the same turn/)).toBeInTheDocument();
    expect(screen.getByText(/A full round without a real move ends/)).toBeInTheDocument();
    expect(rulesName('square8', 2, { edges: 'sides' })).toBe('joined edges');
    expect(rulesName('square8', 2, { edges: 'sides', leaveRing: false })).toBe(
      'starter rules, joined edges'
    );
    fireEvent.click(screen.getByLabelText(/^Sudden death/));
    expect(onChange).toHaveBeenLastCalledWith({ edges: 'sides', claim: 'last-stack' });
    rerender(picker({ classic: true }));
    expect(screen.queryByText(/points win/)).toBeNull();
    expect(screen.queryByText('Board edges')).toBeNull();
    rerender(picker({ edges: 'corners' }));
    expect(screen.queryByLabelText(/^Starter/)).toBeNull();
    rerender(picker(undefined, 'square19'));
    expect(screen.getByText(/192 points win/)).toBeInTheDocument();
    expect(screen.queryByLabelText(/^Starter/)).toBeNull();
    rerender(picker({ leaveRing: false }, 'square19'));
    expect(screen.getByLabelText(/^Standard/)).toBeChecked();
    rerender(picker(undefined, 'hex8'));
    expect(screen.getByText(/96 points win/)).toBeInTheDocument();
    expect(screen.getByText(/rings jumps, it may leave its top or/)).toBeInTheDocument();
    expect(screen.getByLabelText(/^Sudden death/)).toBeInTheDocument();
    expect(screen.queryByText('Board edges')).toBeNull();
  });

  it('have a land target and count real moves with three or four players, also online', () => {
    const picker = (players: number, boardType: GameState['boardType'], value?: RulesChoice) => (
      <RulesPicker
        boardType={boardType}
        numPlayers={players}
        value={value}
        online
        onChange={jest.fn()}
      />
    );
    const { rerender } = render(picker(3, 'square8'));
    const says = (text: string | RegExp) => expect(screen.getByText(text)).toBeInTheDocument();
    says(/30 points win/);
    says('26 spaces win, whatever the others hold.');
    says(/only if at most one player has stacks/);
    says(/A full round without a real move ends/);
    rerender(picker(4, 'square8'));
    says(/27 points win/);
    rerender(picker(4, 'hex8'));
    says('Each player has 15 rings.');
    says(/30 points win/);
    says('19 spaces win, whatever the others hold.');
    expect(rulesName('hex8', 4)).toBeNull();
    for (const [players, value] of [
      [2, { leaveRing: false }],
      [3, { classic: true }],
    ] as const) {
      rerender(picker(players, 'square8', value));
      expect(screen.queryByText(/whatever the others hold/)).toBeNull();
      expect(screen.queryByText(/real move/)).toBeNull();
    }
  });

  it('offer real moves for two players only in a local copy that asks for it', () => {
    const onChange = jest.fn();
    const picker = (players: number, value?: RulesChoice, online = false) => (
      <RulesPicker
        boardType="square8"
        numPlayers={players}
        value={value}
        onChange={onChange}
        online={online}
      />
    );
    const box = () => screen.queryByLabelText('A lost single ring is no real move');
    const { rerender } = render(picker(2));
    expect(box()).toBeNull();
    getClientEnv().VITE_TRIAL_RULES = '1';
    try {
      rerender(picker(3));
      expect(box()).toBeNull();
      const oneOwner = 'You may claim an area only if at most one player has stacks in it.';
      expect(screen.getByText(oneOwner)).toBeInTheDocument();
      expect(screen.getByText('26 spaces win, whatever the others hold.')).toBeInTheDocument();
      expect(rulesName('square8', 3)).toBeNull();
      const claims = () => screen.getByLabelText('Claims: stacks of one player at most');
      expect(claims()).toBeChecked();
      fireEvent.click(claims());
      expect(onChange).toHaveBeenLastCalledWith({ claimStacks: false });
      rerender(picker(3, { claimStacks: false }));
      expect(claims()).not.toBeChecked();
      expect(screen.queryByText(oneOwner)).toBeNull();
      expect(screen.getByText(/30 points win/)).toBeInTheDocument();
      fireEvent.click(claims());
      expect(onChange).toHaveBeenLastCalledWith({ claimStacks: undefined });
      expect(rulesName('square8', 3, { claimStacks: true })).toBeNull();
      expect(rulesName('square8', 3, { claimStacks: false })).toBe('looser claims');
      expect(rulesName('hexagonal', 3, { claimStacks: true })).toBe('stricter claims');
      expect(rulesName('hexagonal', 3, { claimStacks: false })).toBeNull();
      expect(rulesName('square8', 2, { claimStacks: true })).toBeNull();
      expect(rulesName('square8', 3, { classic: true })).toBe('classic rules');
      rerender(picker(2, undefined, true));
      expect(box()).toBeNull();
      rerender(picker(2, { classic: true }));
      expect(box()).toBeNull();
      rerender(picker(2, { leaveRing: false }));
      fireEvent.click(screen.getByLabelText('A lost single ring is no real move'));
      expect(onChange).toHaveBeenLastCalledWith({ leaveRing: false, realMoves: true });
      rerender(picker(2, { leaveRing: false, realMoves: true }));
      expect(screen.getByText(/A full round without a real move ends/)).toBeInTheDocument();
      expect(rulesName('square8', 2, { leaveRing: false, realMoves: true })).toBe(
        'starter rules, real moves only'
      );
      rerender(picker(2));
      expect(box()).toBeChecked();
      expect(rulesName('square8', 2, { realMoves: false })).toBe('a lost ring is a real move');
      expect(rulesName('square8', 2, { leaveRing: true })).toBeNull();
      expect(rulesName('square8', 2, { leaveRing: true, claim: 'last-stack' })).toBe(
        'sudden death, stacks may leave a ring'
      );
      // It exists for two players only.
      expect(rulesName('square8', 3, { leaveRing: true })).toBeNull();
    } finally {
      delete getClientEnv().VITE_TRIAL_RULES;
    }
  });

  it('are named in the summary only when they are not the standard ones', () => {
    expect(rulesName('square8', 2)).toBeNull();
    expect(rulesName('square8', 2, { claim: 'keep-a-stack' })).toBeNull();
    expect(rulesName('square8', 2, { claim: 'last-stack', edges: 'corners' })).toBe(
      'sudden death, joined edges'
    );
    expect(rulesName('square8', 3, { edges: 'sides' })).toBeNull();
    expect(rulesName('hex8', 2, { claim: 'last-stack' })).toBe('sudden death');
    expect(rulesName('hex8', 2, { classic: true })).toBe('classic rules');
  });
});

describe('joined edges stay on the practice board', () => {
  it('never lets the AI service play a loaded position with joined edges', () => {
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
    expect(localOnly(rulesForNewGame('square8', 2))).toBe(false);
    expect(localOnly(rulesForNewGame('square8', 2, { leaveRing: false }))).toBe(false);
    expect(localOnly(rulesForNewGame('square8', 2, { edges: 'corners' }))).toBe(true);
    expect(localOnly({ boardEdges: 'joined' })).toBe(true);
    expect(localOnly({ claimStacks: 'one-player' })).toBe(true);
    expect(localOnly({ territoryRules: 'land-target' })).toBe(true);
    expect(localOnly({ realMoves: 'played' })).toBe(true);
    // The claim rule is part of the standard game on this board.
    expect(localOnly({ landTarget: 'alone', realMoves: 'played' })).toBe(true);
    expect(localOnly({ landTarget: 'alone', claimStacks: 'one-player', realMoves: 'played' })).toBe(
      false
    );
    expect(localOnly({ leaveRing: 'either' })).toBe(true);
    expect(localOnly(undefined)).toBe(false);
  });

  it.each([
    [{ edges: 'sides' }, /joined edges, so it cannot be written/],
    [undefined, null],
  ] as const)('writes notation for rules %j unless edges are joined', async (mode, message) => {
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
