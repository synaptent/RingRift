import React from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { VictoryModal } from '../../../src/client/components/VictoryModal';
import type { GameResult, Player, GameState } from '../../../src/shared/types/game';
import type { GameEndExplanation } from '../../../src/shared/engine/gameEndExplanation';
import {
  toVictoryViewModel,
  type VictoryViewModel,
} from '../../../src/client/adapters/gameViewModels';

// The result and its lesson both emit events. Keep these UI tests offline.
jest.mock('../../../src/client/services/api', () => ({
  __esModule: true,
  default: { post: jest.fn().mockResolvedValue({}) },
}));

function createPlayers(overrides: Partial<Player>[] = []): Player[] {
  const players: Player[] = [
    {
      id: 'p1',
      username: 'Alice',
      playerNumber: 1,
      type: 'human',
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 5,
      eliminatedRings: 10,
      territorySpaces: 8,
    },
    {
      id: 'p2',
      username: 'Bob',
      playerNumber: 2,
      type: 'human',
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 3,
      eliminatedRings: 8,
      territorySpaces: 4,
    },
  ];

  return players.map((player, index) => ({ ...player, ...(overrides[index] ?? {}) }));
}

function createGameState(players: Player[]): GameState {
  return {
    id: 'game-1',
    boardType: 'square8',
    board: {
      stacks: new Map(),
      markers: new Map(),
      collapsedSpaces: new Map(),
      territories: new Map(),
      formedLines: [],
      eliminatedRings: { 1: 10, 2: 8 },
      size: 8,
      type: 'square8',
    },
    players,
    currentPhase: 'movement',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'completed',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: players.length,
    totalRingsInPlay: 36,
    totalRingsEliminated: 18,
    victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
    territoryVictoryThreshold: 33,
  };
}

function createGameResult(winner: number | undefined, reason: GameResult['reason']): GameResult {
  return {
    winner,
    reason,
    finalScore: {
      ringsEliminated: { 1: 10, 2: 8 },
      territorySpaces: { 1: 8, 2: 4 },
      ringsRemaining: { 1: 5, 2: 3 },
    },
  };
}

describe('VictoryModal – basic rendering', () => {
  it('does not render when isOpen is false', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={false}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.queryByRole('dialog')).toBeNull();
  });

  it('renders when isOpen is true with gameResult', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.getByText(/Alice Wins/i)).toBeInTheDocument();
  });

  it('displays player stats in the final stats table', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByText('Alice')).toBeInTheDocument();
    expect(screen.getByText('Bob')).toBeInTheDocument();
    // Check table headers
    expect(screen.getByText('Rings on Board')).toBeInTheDocument();
    expect(screen.getByText('Rings Eliminated')).toBeInTheDocument();
    expect(screen.getByText('Territory')).toBeInTheDocument();
  });

  it('renders sandbox match summary stats above the final table when provided', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameDurationMs={272000}
        aiAverageThinkTimeMsByPlayer={{ 2: 1200 }}
        sessionRecord={{ wins: 2, losses: 1 }}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByText('Game duration:')).toBeInTheDocument();
    expect(screen.getByText('4m 32s')).toBeInTheDocument();
    expect(screen.getByText('AI avg think time:')).toBeInTheDocument();
    expect(screen.getByText('1.2s')).toBeInTheDocument();
    expect(screen.getByText('Session:')).toBeInTheDocument();
    expect(screen.getByText('2W-1L')).toBeInTheDocument();
  });

  it('keeps host timing names attached to their seats after the score sort', () => {
    const players = createPlayers([
      { type: 'ai', username: 'Oracle', aiProfile: { difficulty: 4, aiType: 'minimax' } },
      { type: 'ai', username: 'Sentinel', aiProfile: { difficulty: 7, aiType: 'mcts' } },
    ]);
    players.push({
      ...players[0],
      id: 'p3',
      username: 'Scout',
      playerNumber: 3,
      aiProfile: { difficulty: 1, aiType: 'random' },
    });
    const state = createGameState(players);
    state.victoryThreshold = 24;
    const result = createGameResult(2, 'ring_elimination');
    result.finalScore = {
      ringsEliminated: { 1: 10, 2: 24, 3: 10 },
      ringsRemaining: { 1: 3, 2: 4, 3: 3 },
      territorySpaces: { 1: 9, 2: 8, 3: 7 },
    };
    const model = toVictoryViewModel(result, players, state);
    expect(
      model?.finalStats.map((s) => [
        s.player.playerNumber,
        s.player.aiInfo.difficulty,
        s.ringsEliminated,
      ])
    ).toEqual([
      [2, 7, 24],
      [1, 4, 10],
      [3, 1, 10],
    ]);
    render(
      <VictoryModal
        isOpen
        isSandbox
        viewModel={model}
        aiAverageThinkTimeMsByPlayer={{ 3: 450, 2: 1200, 1: 800 }}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );
    expect(screen.getByText('800ms').parentElement).toHaveTextContent('Oracle');
    expect(screen.getByText('1.2s').parentElement).toHaveTextContent('Sentinel');
    expect(screen.getByText('450ms').parentElement).toHaveTextContent('Scout');
  });

  it('shows per-player AI average think times when multiple AI seats are timed', () => {
    const players = createPlayers([{ username: 'Oracle' }, { username: 'Sentinel' }]);
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        aiAverageThinkTimeMsByPlayer={{ 1: 1200, 2: 800 }}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByText('AI avg think time:')).toBeInTheDocument();
    expect(screen.getAllByText('Oracle').length).toBeGreaterThan(0);
    expect(screen.getAllByText('Sentinel').length).toBeGreaterThan(0);
    expect(screen.getByText('1.2s')).toBeInTheDocument();
    expect(screen.getByText('800ms')).toBeInTheDocument();
  });
});

describe('VictoryModal – GameEndExplanation-driven copy', () => {
  it('uses LPS-specific copy when explanation has LPS with ANM/FE key', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'last_player_standing');
    const explanation: GameEndExplanation = {
      outcomeType: 'last_player_standing',
      victoryReasonCode: 'victory_last_player_standing',
      primaryConceptId: 'lps_real_actions',
      uxCopy: {
        shortSummaryKey: 'game_end.lps.with_anm_fe.short',
        detailedSummaryKey: 'game_end.lps.with_anm_fe.detailed',
      },
      weirdStateContext: {
        reasonCodes: ['LAST_PLAYER_STANDING_EXCLUSIVE_REAL_ACTIONS'],
        rulesContextTags: ['anm_forced_elimination'],
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        currentUserId="p2"
      />
    );

    expect(screen.getByText('👑 Last Player Standing')).toBeInTheDocument();
    expect(
      screen.getByText(/Alice was the only player able to make real moves/i)
    ).toBeInTheDocument();
  });

  it('uses structural stalemate copy when explanation has stalemate key', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'game_completed');
    const explanation: GameEndExplanation = {
      outcomeType: 'structural_stalemate',
      victoryReasonCode: 'victory_structural_stalemate_tiebreak',
      primaryConceptId: 'structural_stalemate',
      uxCopy: {
        shortSummaryKey: 'game_end.structural_stalemate.short',
        detailedSummaryKey: 'game_end.structural_stalemate.detailed',
      },
      weirdStateContext: {
        reasonCodes: ['STRUCTURAL_STALEMATE_TIEBREAK'],
        rulesContextTags: ['structural_stalemate'],
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByText('🧱 Structural Stalemate')).toBeInTheDocument();
    expect(screen.getByText(/The game reached a structural stalemate/i)).toBeInTheDocument();
  });

  it('uses territory mini-region copy when explanation has mini-region key', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'territory_control');
    const explanation: GameEndExplanation = {
      outcomeType: 'territory_control',
      victoryReasonCode: 'victory_territory_majority',
      primaryConceptId: 'territory_mini_regions',
      uxCopy: {
        shortSummaryKey: 'game_end.territory_mini_region.short',
        detailedSummaryKey: 'game_end.territory_mini_region.detailed',
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByText('🏰 Alice Wins!')).toBeInTheDocument();

    // Assert mini-region semantics without pinning exact prose.
    const description = screen.getByText(/final disconnected mini-region/i);
    expect(description).toBeInTheDocument();
    expect(description).toHaveTextContent(/Territory Control/i);
    expect(description).toHaveTextContent(/rules compared Territory spaces/i);
  });

  it('falls back to legacy copy for unrecognized uxCopy key', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');
    const explanation: GameEndExplanation = {
      outcomeType: 'ring_elimination',
      victoryReasonCode: 'victory_ring_majority',
      primaryConceptId: 'ring_majority',
      uxCopy: {
        shortSummaryKey: 'unknown.key',
        detailedSummaryKey: 'unknown.key',
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    // Falls back to ring elimination copy based on gameResult.reason
    expect(screen.getByText(/Alice Wins/i)).toBeInTheDocument();
    expect(
      screen.getByText(
        /Victory by Ring Elimination: eliminated rings reached the victory threshold/i
      )
    ).toBeInTheDocument();
  });

  it('falls back to legacy copy when explanation is null', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'last_player_standing');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={null}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByText('👑 Last Player Standing')).toBeInTheDocument();
  });

  it('uses "You" wording when current user is the winner with LPS explanation', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'last_player_standing');
    const explanation: GameEndExplanation = {
      outcomeType: 'last_player_standing',
      victoryReasonCode: 'victory_last_player_standing',
      primaryConceptId: 'lps_real_actions',
      uxCopy: {
        shortSummaryKey: 'game_end.lps.with_anm_fe.short',
        detailedSummaryKey: 'game_end.lps.with_anm_fe.detailed',
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        currentUserId="p1" // Winner perspective
      />
    );

    expect(
      screen.getByText(/You were the only player able to make real moves/i)
    ).toBeInTheDocument();
  });
});

describe('VictoryModal – view model props', () => {
  it('renders from pre-transformed viewModel prop', () => {
    const viewModel: VictoryViewModel = {
      isVisible: true,
      title: '🏆 Custom Title',
      description: 'Custom description from view model',
      titleColorClass: 'text-green-400',
      winner: {
        id: 'p1',
        playerNumber: 1,
        username: 'Alice',
        isCurrentPlayer: false,
        isUserPlayer: true,
        colorClass: 'bg-blue-500',
        ringStats: { inHand: 5, onBoard: 10, eliminated: 3, total: 18 },
        territorySpaces: 8,
        aiInfo: { isAI: false },
      },
      finalStats: [
        {
          player: {
            id: 'p1',
            playerNumber: 1,
            username: 'Alice',
            isCurrentPlayer: false,
            isUserPlayer: true,
            colorClass: 'bg-blue-500',
            ringStats: { inHand: 5, onBoard: 10, eliminated: 3, total: 18 },
            territorySpaces: 8,
            aiInfo: { isAI: false },
          },
          ringsOnBoard: 10,
          ringsEliminated: 3,
          territorySpaces: 8,
          totalMoves: 25,
          isWinner: true,
        },
      ],
      gameSummary: {
        boardType: 'square8',
        totalTurns: 25,
        playerCount: 2,
        isRated: false,
      },
      userWon: true,
      userLost: false,
      isDraw: false,
    };

    render(
      <VictoryModal
        isOpen={true}
        viewModel={viewModel}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByText('🏆 Custom Title')).toBeInTheDocument();
    expect(screen.getByText('Custom description from view model')).toBeInTheDocument();
  });
});

describe('VictoryModal – weird state teaching link', () => {
  it('shows "What happened?" link for LPS with ANM/FE explanation', async () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'last_player_standing');
    const explanation: GameEndExplanation = {
      outcomeType: 'last_player_standing',
      victoryReasonCode: 'victory_last_player_standing',
      primaryConceptId: 'lps_real_actions',
      uxCopy: {
        shortSummaryKey: 'game_end.lps.with_anm_fe.short',
        detailedSummaryKey: 'game_end.lps.with_anm_fe.detailed',
      },
      weirdStateContext: {
        reasonCodes: ['LAST_PLAYER_STANDING_EXCLUSIVE_REAL_ACTIONS'],
        rulesContextTags: ['anm_forced_elimination'],
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    const helpLink = await screen.findByRole('button', { name: /What happened\?/i });
    expect(helpLink).toBeInTheDocument();
  });

  it('shows "What happened?" link for structural stalemate explanation', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'game_completed');
    const explanation: GameEndExplanation = {
      outcomeType: 'structural_stalemate',
      victoryReasonCode: 'victory_structural_stalemate_tiebreak',
      primaryConceptId: 'structural_stalemate',
      uxCopy: {
        shortSummaryKey: 'game_end.structural_stalemate.short',
        detailedSummaryKey: 'game_end.structural_stalemate.detailed',
      },
      weirdStateContext: {
        reasonCodes: ['STRUCTURAL_STALEMATE_TIEBREAK'],
        rulesContextTags: ['structural_stalemate'],
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    const helpLink = screen.getByRole('button', { name: /What happened\?/i });
    expect(helpLink).toBeInTheDocument();
  });

  it('suppresses "What happened?" link for territory ANM no-action explanations', async () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'territory_control');
    const explanation: GameEndExplanation = {
      outcomeType: 'territory_control',
      victoryReasonCode: 'victory_territory_majority',
      primaryConceptId: 'territory_mini_regions',
      uxCopy: {
        shortSummaryKey: 'game_end.territory_mini_region.short',
        detailedSummaryKey: 'game_end.territory_mini_region.detailed',
      },
      weirdStateContext: {
        reasonCodes: ['ANM_TERRITORY_NO_ACTIONS'],
        primaryReasonCode: 'ANM_TERRITORY_NO_ACTIONS',
        rulesContextTags: ['territory_mini_region'],
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.queryByRole('button', { name: /What happened\?/i })).toBeNull();
  });

  it('shows forced-elimination weird-state banner copy for ANM/LPS explanation', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'last_player_standing');
    const explanation: GameEndExplanation = {
      outcomeType: 'last_player_standing',
      victoryReasonCode: 'victory_last_player_standing',
      primaryConceptId: 'lps_real_actions',
      uxCopy: {
        shortSummaryKey: 'game_end.lps.with_anm_fe.short',
        detailedSummaryKey: 'game_end.lps.with_anm_fe.detailed',
      },
      weirdStateContext: {
        reasonCodes: ['LAST_PLAYER_STANDING_EXCLUSIVE_REAL_ACTIONS'],
        primaryReasonCode: 'LAST_PLAYER_STANDING_EXCLUSIVE_REAL_ACTIONS',
        rulesContextTags: ['anm_forced_elimination'],
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    render(
      <VictoryModal
        isOpen
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByText(/What happened\?/i)).toBeInTheDocument();
    expect(screen.getByText(/only player able to make real moves/i)).toBeInTheDocument();
  });
});

describe('postgame challenge sharing', () => {
  const url = window.location.origin + '/sandbox?preset=sq8-1h-1ai';
  const share = jest.fn<Promise<void>, [ShareData]>();
  const write = jest.fn<Promise<void>, [string]>();
  const originalShare = Object.getOwnPropertyDescriptor(navigator, 'share');
  const originalClipboard = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  function modal() {
    const players = createPlayers();
    return render(
      <VictoryModal
        isOpen
        players={players}
        gameState={createGameState(players)}
        gameResult={createGameResult(undefined, 'draw')}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );
  }
  const button = () =>
    screen.getByRole('button', { name: /share an AI practice link|link copied/i });
  async function click() {
    await act(async () => {
      fireEvent.click(button());
    });
  }
  function pendingShare() {
    let fail!: (error: Error) => void;
    share.mockReturnValueOnce(
      new Promise<void>((_, reject) => {
        fail = reject;
      })
    );
    return () => fail(new Error('late'));
  }
  beforeEach(() => {
    jest.useFakeTimers();
    share.mockReset().mockResolvedValue(undefined);
    write.mockReset().mockResolvedValue(undefined);
    Object.defineProperty(navigator, 'share', { configurable: true, value: share });
    Object.defineProperty(navigator, 'clipboard', {
      configurable: true,
      value: { writeText: write },
    });
  });
  afterEach(() => {
    if (originalShare) Object.defineProperty(navigator, 'share', originalShare);
    else Reflect.deleteProperty(navigator, 'share');
    if (originalClipboard) Object.defineProperty(navigator, 'clipboard', originalClipboard);
    else Reflect.deleteProperty(navigator, 'clipboard');
    jest.useRealTimers();
  });

  it('describes AI practice on the button and the native share sheet', async () => {
    modal();
    const control = screen.getByRole('button', { name: 'Share an AI Practice Link' });
    await act(async () => {
      fireEvent.click(control);
    });
    expect(share).toHaveBeenCalledWith({
      url,
      title: 'Play RingRift against AI',
      text: 'Try your own game of RingRift against AI.',
    });
    expect(write).not.toHaveBeenCalled();
  });

  function advance(ms: number) {
    act(() => {
      jest.advanceTimersByTime(ms);
    });
  }

  it.each(['grant', 'refuse'])(
    'only starts the manual wait after native sharing fails (%s)',
    async (reply) => {
      modal();
      const fail = pendingShare();
      let finish!: () => void;
      write.mockReturnValueOnce(
        new Promise<void>((resolve, reject) => {
          finish = () => (reply === 'grant' ? resolve() : reject(new Error('late')));
        })
      );
      await click();
      advance(3000);
      expect(write).not.toHaveBeenCalled();
      expect(screen.queryByRole('textbox')).toBeNull();
      await act(async () => fail());
      expect(write).toHaveBeenCalledWith(url);
      button().focus();
      advance(1499);
      expect(screen.queryByRole('textbox')).toBeNull();
      advance(1);
      expect(button()).toHaveFocus();
      const input = screen.getByRole('textbox', { name: /copy this link/i });
      expect(input).toHaveValue(url);
      expect(input).toHaveAttribute('readonly');
      input.focus();
      await act(async () => finish());
      expect(input).toHaveFocus();
      expect(button()).toHaveTextContent(
        reply === 'grant' ? 'Link Copied!' : 'Share an AI Practice Link'
      );
      advance(2000);
      expect(input).toHaveFocus();
    }
  );

  it('clears the pending clipboard wait when the dialog closes', async () => {
    Reflect.deleteProperty(navigator, 'share');
    const view = modal();
    write.mockReturnValueOnce(new Promise<void>(() => {}));
    await click();
    view.unmount();
    jest.runAllTicks();
    expect(jest.getTimerCount()).toBe(0);
  });

  it('prefers native sharing and leaves the clipboard alone on success and cancellation', async () => {
    modal();
    await click();
    expect(share).toHaveBeenCalledWith(expect.objectContaining({ url }));
    expect(write).not.toHaveBeenCalled();
    share.mockRejectedValueOnce(new DOMException('Cancelled', 'AbortError'));
    await click();
    expect(write).not.toHaveBeenCalled();
    expect(button()).toHaveTextContent('Share an AI Practice Link');
    expect(screen.queryByRole('textbox')).toBeNull();
  });

  it('shows a new two-second confirmation for each successful fallback', async () => {
    modal();
    share.mockRejectedValueOnce(new Error('not supported'));
    await click();
    expect(write).toHaveBeenCalledWith(url);
    expect(button()).toHaveTextContent('Link Copied!');
    Reflect.deleteProperty(navigator, 'share');
    act(() => {
      jest.advanceTimersByTime(1500);
    });
    await click();
    expect(write).toHaveBeenCalledTimes(2);
    act(() => {
      jest.advanceTimersByTime(1999);
    });
    expect(button()).toHaveTextContent('Link Copied!');
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(button()).toHaveTextContent('Share an AI Practice Link');
  });

  it.each(['unavailable', 'denied'])(
    'offers manual selection when clipboard access is %s',
    async (reason) => {
      modal();
      Reflect.deleteProperty(navigator, 'share');
      if (reason === 'unavailable') Reflect.deleteProperty(navigator, 'clipboard');
      else write.mockRejectedValueOnce(new Error('denied'));
      await click();
      expect(button()).toHaveTextContent('Share an AI Practice Link');
      const link = screen.getByRole('textbox', { name: /copy this link/i });
      expect(link).toHaveValue(url);
      expect(link).toHaveAttribute('readonly');
      fireEvent.focus(link);
      expect(link).toHaveProperty('selectionEnd', url.length);
    }
  );

  it('never falls back after closing the dialog', async () => {
    const fail = pendingShare();
    const view = modal();
    await click();
    view.unmount();
    await act(async () => fail());
    expect(write).not.toHaveBeenCalled();
  });

  it('never falls back after a newer share was cancelled', async () => {
    const fail = pendingShare();
    modal();
    await click();
    share.mockRejectedValueOnce({ name: 'AbortError' });
    await click();
    await act(async () => fail());
    expect(write).not.toHaveBeenCalled();
  });

  it('ignores older clipboard success after a newer manual fallback', async () => {
    Reflect.deleteProperty(navigator, 'share');
    let accept!: () => void;
    write.mockReturnValueOnce(
      new Promise<void>((resolve) => {
        accept = resolve;
      })
    );
    modal();
    await click();
    write.mockRejectedValueOnce(new Error('denied'));
    await click();
    await act(async () => accept());
    expect(button()).toHaveTextContent('Share an AI Practice Link');
    expect(screen.getByRole('textbox')).toHaveValue(url);
  });
});

describe('VictoryModal – action buttons', () => {
  it('calls onClose when Close button is clicked', async () => {
    const onClose = jest.fn();
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={onClose}
        onReturnToLobby={jest.fn()}
      />
    );

    const closeButton = screen.getByRole('button', { name: /Close/i });
    await userEvent.click(closeButton);

    expect(onClose).toHaveBeenCalled();
  });

  it('calls onReturnToLobby when Return to Lobby button is clicked', async () => {
    const onReturnToLobby = jest.fn();
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={onReturnToLobby}
      />
    );

    const lobbyButton = screen.getByRole('button', { name: /Return to Lobby/i });
    await userEvent.click(lobbyButton);

    expect(onReturnToLobby).toHaveBeenCalled();
  });

  it('shows Play Again button when onRematch is provided', () => {
    const onRematch = jest.fn();
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRematch={onRematch}
      />
    );

    const rematchButton = screen.getByRole('button', { name: /Play Again/i });
    expect(rematchButton).toBeInTheDocument();
  });

  it('confirms a saved review without promising training', () => {
    const players = createPlayers();
    render(
      <VictoryModal
        isOpen
        gameResult={createGameResult(1, 'ring_elimination')}
        players={players}
        gameState={createGameState(players)}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onSubmitForTraining={jest.fn()}
        trainingSubmission={{
          isAvailable: false,
          isSubmitting: false,
          wasSubmitted: true,
          error: null,
        }}
      />
    );
    expect(screen.getByText(/saved for replay review/i)).toBeInTheDocument();
    expect(screen.queryByText(/will be used/i)).not.toBeInTheDocument();
  });

  it('shows a training availability note when sharing is unavailable', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onSubmitForTraining={jest.fn()}
        trainingSubmission={{
          isAvailable: false,
          isSubmitting: false,
          wasSubmitted: false,
          error: null,
          availabilityNote:
            'The replay service is unavailable. You can still review your game here.',
        }}
      />
    );

    expect(screen.getByText('Replay sharing unavailable')).toBeInTheDocument();
    expect(screen.getByText(/You can still review your game here/i)).toBeInTheDocument();
    expect(
      screen.queryByRole('button', { name: /Share this win for review/i })
    ).not.toBeInTheDocument();
  });
});

describe('VictoryModal – draw result', () => {
  it('displays draw message when result is a draw', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(undefined, 'draw');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );

    expect(screen.getByText('🤝 Draw!')).toBeInTheDocument();
    expect(screen.getByText(/ended in a stalemate/i)).toBeInTheDocument();
  });
});

describe('VictoryModal rematch deadline', () => {
  const now = Date.parse('2026-01-01T12:00:00Z');
  const at = (ms: number) => new Date(now + ms).toISOString();
  const respond = jest.fn();
  beforeEach(() => {
    jest.useFakeTimers().setSystemTime(now);
    respond.mockClear();
  });
  afterEach(() => {
    jest.useRealTimers();
  });

  function offer(expiresAt: string, isRequester = false) {
    const players = createPlayers();
    return (
      <VictoryModal
        isOpen
        players={players}
        gameState={createGameState(players)}
        gameResult={createGameResult(1, 'ring_elimination')}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRequestRematch={jest.fn()}
        onAcceptRematch={respond}
        onDeclineRematch={respond}
        rematchStatus={{
          status: 'pending',
          isPending: true,
          isRequester,
          requestId: 'offer',
          expiresAt,
        }}
      />
    );
  }

  it.each([1, 999])('keeps the offer usable for the last %i ms only', (ms) => {
    render(offer(at(ms)));
    expect(screen.getByText('1s remaining')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Decline' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Accept' }));
    expect(respond).toHaveBeenCalledWith('offer');
    act(() => {
      jest.advanceTimersByTime(ms);
    });
    expect(screen.getByText('Rematch offer expired')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^(Accept|Decline)$/ })).toBeNull();
  });

  it.each(['not-a-date', '', at(0), at(-1)])('hides controls for deadline %s', (date) => {
    render(offer(date));
    expect(screen.getByText('Rematch offer expired')).toBeInTheDocument();
    expect(screen.queryByText(/NaN/)).toBeNull();
    expect(screen.queryByRole('button', { name: /^(Accept|Decline)$/ })).toBeNull();
  });

  it('updates the requester at second boundaries and forgets a removed deadline', () => {
    const view = render(offer(at(1500), true));
    expect(screen.getByText('2s remaining')).toBeInTheDocument();
    act(() => {
      jest.advanceTimersByTime(500);
    });
    expect(screen.getByText('1s remaining')).toBeInTheDocument();
    view.rerender(offer(''));
    expect(screen.getByText('Rematch offer expired')).toBeInTheDocument();
  });

  it('uses the replacement deadline on its first render and clears the timer on unmount', () => {
    const renders: string[] = [];
    const panel = (ms: number) => (
      <React.Profiler
        id="rematch"
        onRender={() => {
          renders.push(document.body.textContent ?? '');
        }}
      >
        {offer(at(ms))}
      </React.Profiler>
    );
    const view = render(panel(-1));
    renders.length = 0;
    view.rerender(panel(3000));
    expect(renders[0]).toContain('3s remaining');
    view.unmount();
    expect(jest.getTimerCount()).toBe(0);
  });

  it.each(['Accept', 'Decline'])(
    'checks the wall clock on a late %s before a timer tick',
    (label) => {
      render(offer(at(3000)));
      jest.setSystemTime(now + 3000);
      fireEvent.click(screen.getByRole('button', { name: label }));
      expect(respond).not.toHaveBeenCalled();
    }
  );
});

describe('VictoryModal – rematch states', () => {
  it('shows accepted message when rematch is accepted', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRequestRematch={jest.fn()}
        rematchStatus={{ status: 'accepted', isPending: false, isRequester: false }}
      />
    );

    expect(screen.getByText('Rematch on! Joining new game...')).toBeInTheDocument();
  });

  it('shows declined message when rematch is declined', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRequestRematch={jest.fn()}
        rematchStatus={{ status: 'declined', isPending: false, isRequester: false }}
      />
    );

    expect(screen.getByText('Rematch declined')).toBeInTheDocument();
  });

  it('shows expired message with request button when rematch expired', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');
    const onRequestRematch = jest.fn();

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRequestRematch={onRequestRematch}
        rematchStatus={{ status: 'expired', isPending: false, isRequester: false }}
      />
    );

    expect(screen.getByText('Rematch offer expired')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Play Again\?/i })).toBeInTheDocument();
  });

  it('shows accept/decline buttons when opponent requests rematch', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');
    const onAcceptRematch = jest.fn();
    const onDeclineRematch = jest.fn();
    // Set expires 30 seconds in the future
    const expiresAt = new Date(Date.now() + 30000).toISOString();

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRequestRematch={jest.fn()}
        onAcceptRematch={onAcceptRematch}
        onDeclineRematch={onDeclineRematch}
        rematchStatus={{
          status: 'pending',
          isPending: true,
          isRequester: false,
          requestId: 'req-123',
          requesterUsername: 'OpponentPlayer',
          expiresAt,
        }}
      />
    );

    expect(screen.getByText('OpponentPlayer wants a rematch!')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Accept/i })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Decline/i })).toBeInTheDocument();
  });

  it('shows waiting message when current user requested rematch', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');
    const expiresAt = new Date(Date.now() + 30000).toISOString();

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRequestRematch={jest.fn()}
        rematchStatus={{
          status: 'pending',
          isPending: true,
          isRequester: true,
          expiresAt,
        }}
      />
    );

    expect(screen.getByText('Waiting for opponent...')).toBeInTheDocument();
  });

  it('shows request rematch button when no pending request', () => {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');
    const onRequestRematch = jest.fn();

    render(
      <VictoryModal
        isOpen={true}
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRequestRematch={onRequestRematch}
      />
    );

    expect(screen.getByRole('button', { name: /Play Again\?/i })).toBeInTheDocument();
  });

  async function openResultLesson() {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'last_player_standing');
    const onClose = jest.fn();
    const explanation: GameEndExplanation = {
      outcomeType: 'last_player_standing',
      victoryReasonCode: 'victory_last_player_standing',
      primaryConceptId: 'lps_real_actions',
      uxCopy: {
        shortSummaryKey: 'game_end.lps.with_anm_fe.short',
        detailedSummaryKey: 'game_end.lps.with_anm_fe.detailed',
      },
      weirdStateContext: {
        reasonCodes: ['LAST_PLAYER_STANDING_EXCLUSIVE_REAL_ACTIONS'],
        primaryReasonCode: 'LAST_PLAYER_STANDING_EXCLUSIVE_REAL_ACTIONS',
        rulesContextTags: ['anm_forced_elimination'],
      },
      boardType: 'square8',
      numPlayers: 2,
      winnerPlayerId: 'p1',
    };

    const { unmount } = render(
      <VictoryModal
        isOpen
        gameResult={gameResult}
        players={players}
        gameState={gameState}
        gameEndExplanation={explanation}
        onClose={onClose}
        onReturnToLobby={jest.fn()}
      />
    );

    const helpLink = await screen.findByRole('button', { name: /What happened\?/i });
    expect(helpLink).toBeInTheDocument();

    await userEvent.click(helpLink);
    return { onClose, unmount };
  }

  it('restores the page when navigation unmounts both the result and its lesson', async () => {
    const previous = document.body.style.overflow;
    const opener = document.createElement('button');
    document.body.append(opener);
    try {
      opener.focus();
      document.body.style.overflow = 'auto';
      const { unmount } = await openResultLesson();
      expect(screen.getAllByRole('dialog')).toHaveLength(2);
      expect(document.body.style.overflow).toBe('hidden');
      unmount();
      expect(document.body.style.overflow).toBe('auto');
      expect(opener).toHaveFocus();
    } finally {
      document.body.style.overflow = previous;
      opener.remove();
    }
  });

  it('invokes telemetry-friendly teaching overlay from weird-state link and closes modal', async () => {
    const { onClose } = await openResultLesson();
    // Closing the modal should still work after invoking the teaching overlay entrypoint.
    const closeButtons = screen.getAllByRole('button', { name: /Close/i });
    await userEvent.click(closeButtons[0]);
    expect(onClose).toHaveBeenCalled();
  });
});

it('reviews recorded positions from the result and returns without closing the game', async () => {
  const user = userEvent.setup();
  const players = createPlayers();
  const gameState = createGameState(players);
  const start = createGameState(players).board;
  const move = {
    id: 'first',
    type: 'place_ring',
    player: 1,
    to: { x: 3, y: 3 },
    placementCount: 2,
    moveNumber: 1,
    timestamp: new Date(),
    thinkTime: 0,
  } as const;
  const load = jest.fn().mockResolvedValue({
    moves: [move],
    boardAt: (i: number) => (i === 0 ? start : gameState.board),
  });
  const onClose = jest.fn();
  render(
    <VictoryModal
      isOpen
      players={players}
      gameState={gameState}
      gameResult={createGameResult(1, 'ring_elimination')}
      onClose={onClose}
      onReturnToLobby={jest.fn()}
      onReview={load}
    />
  );
  expect(load).not.toHaveBeenCalled();
  await user.click(screen.getByRole('button', { name: 'Review game' }));
  expect(await screen.findByText(/Starting position/i)).toBeInTheDocument();
  expect(screen.queryByText('Return to Live')).not.toBeInTheDocument();
  await user.click(screen.getByLabelText('Step forward'));
  expect(screen.getByTestId('review-step')).toHaveTextContent(/Player 1.*d5/i);
  expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
  await user.keyboard('{Escape}');
  expect(await screen.findByText(/Alice Wins/i)).toBeInTheDocument();
  expect(onClose).not.toHaveBeenCalled();
  expect(load).toHaveBeenCalledTimes(1);
});

it('explains a failed review and allows retry without reseating the player', async () => {
  const user = userEvent.setup();
  const players = createPlayers();
  const end = createGameState(players);
  const load = jest
    .fn()
    .mockRejectedValueOnce(new Error('Cannot replay move 2.'))
    .mockResolvedValueOnce({
      moves: [{ player: 1, type: 'skip_placement' }],
      boardAt: () => end.board,
    });
  render(
    <VictoryModal
      isOpen
      players={players}
      gameState={end}
      gameResult={createGameResult(1, 'ring_elimination')}
      onClose={jest.fn()}
      onReturnToLobby={jest.fn()}
      onReview={load}
    />
  );
  await user.click(screen.getByRole('button', { name: 'Review game' }));
  expect(await screen.findByRole('alert')).toHaveTextContent(/Cannot replay move 2/);
  expect(screen.queryByLabelText('Move scrubber')).toBeNull();
  await user.click(screen.getByRole('button', { name: 'Try again' }));
  expect(await screen.findByText(/Starting position/i)).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Back to result' }));
  expect(await screen.findByText(/Alice Wins/i)).toBeInTheDocument();
});
