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
import {
  onlineRulesChoice,
  rulesForNewGame,
  type RulesChoice,
} from '../../../src/shared/engine/standardRules';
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
      pointsTarget: 60,
      territoryClaim: 'stack-at-start',
      leaveRing: 'jumps',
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
    expect(hud.victoryProgress?.points).toEqual({ threshold: 60 });
    render(
      <AccessibilityProvider>
        <PlayerPanel player={hud.players[0]} ringGoal={24} pointsGoal={60} territoryGoal={32} />
        <WaysToWin ringGoal={24} pointsGoal={60} territoryGoal={32} />
      </AccessibilityProvider>
    );
    expect(screen.getByTestId('player-panel-1')).toHaveTextContent('Points12 of 60');
    expect(screen.queryByText('Rings out')).toBeNull();
    expect(screen.getByText(/^Score 60 points\./)).toBeInTheDocument();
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
    expect(text.reason).toBe('Player 1 scored 75 points. The first to 60 wins.');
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
    expect(table).toHaveTextContent('Points60 wins');
    expect(table).toHaveTextContent('Player 1 (winner)758');
    expect(table).not.toHaveTextContent('Rings out');
  });

  it('can be changed and explain themselves on a small board', () => {
    const onChange = jest.fn();
    const picker = (value?: RulesChoice, boardType: GameState['boardType'] = 'square8') => (
      <RulesPicker boardType={boardType} numPlayers={2} value={value} onChange={onChange} />
    );
    const says = (text: RegExp) => expect(screen.getByText(text)).toBeInTheDocument();
    const { rerender } = render(picker());
    expect(screen.getByLabelText(/^Skilled/)).toBeChecked();
    says(/60 points win/);
    says(/^32 spaces win if you hold more than the other player/);
    says(/rings jumps, it may leave its top or/);
    says(/cannot be jumped again in the same turn/);
    says(/you controlled no stack when your turn began, you may claim nothing/);
    says(/when you have no rings left to place, also with stacks, or/);
    expect(screen.queryByText(/is far ahead/)).toBeNull();

    fireEvent.click(screen.getByLabelText(/^Simple/));
    expect(onChange).toHaveBeenLastCalledWith({ level: 'simple' });
    rerender(picker({ level: 'simple' }));
    expect(screen.getByLabelText(/^Simple/)).toBeChecked();
    says(/36 points win/);
    says(/only if you still control a stack after paying/);
    says(/when you control no stack and cannot place a ring/);
    expect(screen.queryByText(/may leave its top or/)).toBeNull();

    fireEvent.click(screen.getByLabelText(/^Expert/));
    expect(onChange).toHaveBeenLastCalledWith({ level: 'expert' });
    rerender(picker({ level: 'expert' }));
    says(/72 points win/);
    says(/moves or jumps, it may leave its top or/);
    says(/is far ahead, that limit is off and every player may claim/);
    says(/when you control no stack, or when you have no rings left/);

    fireEvent.click(screen.getByLabelText(/^Classic/));
    expect(onChange).toHaveBeenLastCalledWith({ classic: true });
    rerender(picker({ classic: true }));
    expect(screen.queryByText(/points win/)).toBeNull();
    expect(screen.queryByText('Board edges')).toBeNull();
    rerender(picker(undefined, 'hex8'));
    says(/96 points win/);
    says(/^31 spaces win/);
    expect(screen.queryByText('Board edges')).toBeNull();
  });

  it('have no levels on joined edges and on the other boards', () => {
    const onChange = jest.fn();
    const picker = (value?: RulesChoice, boardType: GameState['boardType'] = 'square8') => (
      <RulesPicker boardType={boardType} numPlayers={2} value={value} onChange={onChange} />
    );
    const { rerender } = render(picker());
    fireEvent.click(screen.getByLabelText(/^Joined sidesLeft/));
    expect(onChange).toHaveBeenLastCalledWith({ edges: 'sides' });
    rerender(picker({ edges: 'sides' }));
    expect(screen.getByText(/54 points win/)).toBeInTheDocument();
    expect(screen.getByText(/cannot be jumped again in the same turn/)).toBeInTheDocument();
    expect(screen.queryByLabelText(/^Skilled/)).toBeNull();
    fireEvent.click(screen.getByLabelText(/^Starter/));
    expect(onChange).toHaveBeenLastCalledWith({ edges: 'sides', leaveRing: false });
    fireEvent.click(screen.getByLabelText(/^Sudden death/));
    expect(onChange).toHaveBeenLastCalledWith({ edges: 'sides', claim: 'last-stack' });
    rerender(picker({ edges: 'corners' }));
    expect(screen.queryByLabelText(/^Starter/)).toBeNull();
    for (const value of [undefined, { leaveRing: false }, { level: 'expert' }] as const) {
      rerender(picker(value, 'square19'));
      expect(screen.getByText(/192 points win/)).toBeInTheDocument();
      expect(screen.getByLabelText(/^Standard/)).toBeChecked();
      expect(screen.queryByLabelText(/^(Starter|Expert)/)).toBeNull();
    }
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
    says(/42 points win/);
    says('24 spaces win, whatever the others hold.');
    says(/only if at most one player has stacks/);
    says(/A full round without a real move ends/);
    rerender(picker(4, 'square8'));
    says(/36 points win/);
    rerender(picker(4, 'hex8'));
    says('Each player has 15 rings.');
    says(/48 points win/);
    says('19 spaces win, whatever the others hold.');
    rerender(picker(3, 'square8', { classic: true }));
    expect(screen.queryByText(/whatever the others hold/)).toBeNull();
    expect(screen.queryByText(/real move/)).toBeNull();
  });

  it('offer another claim rule only in a local copy that asks for it', () => {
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
    const claims = () => screen.queryByLabelText('Claims: stacks of one player at most');
    const { rerender } = render(picker(3));
    expect(claims()).toBeNull();
    getClientEnv().VITE_TRIAL_RULES = '1';
    try {
      rerender(picker(3, {}));
      const oneOwner = 'You may claim an area only if at most one player has stacks in it.';
      expect(screen.getByText(oneOwner)).toBeInTheDocument();
      expect(claims()).toBeChecked();
      fireEvent.click(claims()!);
      expect(onChange).toHaveBeenLastCalledWith({ claimStacks: false });
      rerender(picker(3, { claimStacks: false }));
      expect(claims()).not.toBeChecked();
      expect(screen.queryByText(oneOwner)).toBeNull();
      expect(screen.getByText(/42 points win/)).toBeInTheDocument();
      fireEvent.click(claims()!);
      expect(onChange).toHaveBeenLastCalledWith({ claimStacks: undefined });
      for (const [players, value, online] of [
        [2, undefined, false],
        [3, undefined, true],
        [3, { classic: true }, false],
      ] as const) {
        rerender(picker(players, value, online));
        expect(claims()).toBeNull();
      }
    } finally {
      delete getClientEnv().VITE_TRIAL_RULES;
    }
  });

  it('have a short name unless the board has only one set', () => {
    expect(rulesName('square8', 2)).toBe('skilled rules');
    expect(rulesName('square8', 3, { level: 'simple', edges: 'sides' })).toBe('simple rules');
    expect(rulesName('hex8', 4, { level: 'expert', claim: 'last-stack' })).toBe('expert rules');
    expect(rulesName('hex8', 2, { classic: true })).toBe('classic rules');
    expect(rulesName('square8', 3, { claimStacks: true })).toBe('skilled rules');
    expect(rulesName('square8', 3, { claimStacks: false })).toBe('skilled rules, looser claims');
    expect(rulesName('square8', 2, { edges: 'sides' })).toBe('joined edges');
    expect(rulesName('square8', 2, { edges: 'sides', leaveRing: false })).toBe(
      'starter rules, joined edges'
    );
    expect(rulesName('square8', 2, { claim: 'last-stack', edges: 'corners' })).toBe(
      'sudden death, joined edges'
    );
    expect(rulesName('square19', 2, { claim: 'keep-a-stack', level: 'expert' })).toBeNull();
    expect(rulesName('square19', 2, { claim: 'last-stack' })).toBe('sudden death');
    expect(rulesName('hexagonal', 3, { claimStacks: true })).toBe('stricter claims');
    expect(rulesName('hexagonal', 3, { claimStacks: false })).toBeNull();
  });
});

it('asks the server only for choices that the board has', () => {
  // The picker keeps a choice when the board changes.
  const kept: RulesChoice = { level: 'expert', claim: 'last-stack', edges: 'sides' };
  expect(onlineRulesChoice('hex8', kept)).toEqual({ level: 'expert' });
  expect(onlineRulesChoice('square19', kept)).toEqual({ claim: 'last-stack' });
  expect(onlineRulesChoice('square19', { ...kept, classic: true })).toEqual({ classic: true });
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
    expect(localOnly(rulesForNewGame('square8', 2, { level: 'simple' }))).toBe(false);
    expect(localOnly(rulesForNewGame('square8', 2, { level: 'expert' }))).toBe(false);
    expect(localOnly(rulesForNewGame('square8', 2, { edges: 'corners' }))).toBe(true);
    expect(localOnly({ boardEdges: 'joined' })).toBe(true);
    expect(localOnly({ claimStacks: 'one-player' })).toBe(true);
    expect(localOnly({ territoryRules: 'land-target' })).toBe(true);
    expect(localOnly({ realMoves: 'played' })).toBe(true);
    expect(localOnly({ recovery: 'empty-hand' })).toBe(true);
    expect(localOnly({ landTarget: 'alone', claimStacks: 'one-player', realMoves: 'played' })).toBe(
      true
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
