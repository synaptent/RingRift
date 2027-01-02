import React from 'react';
import { act, fireEvent, render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import '@testing-library/jest-dom';
import { useRematchPress } from '../../../src/client/hooks/useRematchPress';
import type { GameReviewLoader } from '../../../src/client/services/gameReview';
import { VictoryModal } from '../../../src/client/components/VictoryModal';
import { Dialog } from '../../../src/client/components/ui/Dialog';
import type { GameResult, Player, GameState } from '../../../src/shared/types/game';
import type { GameEndExplanation } from '../../../src/shared/engine/gameEndExplanation';
import { toVictoryViewModel } from '../../../src/client/adapters/gameViewModels';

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
    ...(winner !== undefined && { winner }),
    reason,
    finalScore: {
      ringsEliminated: { 1: 10, 2: 8 },
      territorySpaces: { 1: 8, 2: 4 },
      ringsRemaining: { 1: 5, 2: 3 },
    },
  };
}

it('offers a failed guest recording again without leaving the result', async () => {
  const players = createPlayers();
  const props = {
    isOpen: true,
    players,
    gameState: createGameState(players),
    gameResult: createGameResult(2, 'timeout'),
    onClose: jest.fn(),
    onReturnToLobby: jest.fn(),
    onRematch: jest.fn(),
  };
  const retry = jest.fn();
  const label = 'Try saving this game again';
  const { rerender } = render(<VictoryModal {...props} isSandbox />);
  expect(screen.queryByText(label)).toBeNull();
  rerender(<VictoryModal {...props} isSandbox onRetryGuestSave={retry} />);
  const button = screen.getByRole('button', { name: label });
  await userEvent.click(button);
  expect(retry).toHaveBeenCalledTimes(1);
  expect(props.onClose).not.toHaveBeenCalled();
  expect(props.onRematch).not.toHaveBeenCalled();
  expect(props.onReturnToLobby).not.toHaveBeenCalled();
  rerender(<VictoryModal {...props} isSandbox />);
  await act(async () => {});
  expect(button).not.toBeInTheDocument();
  expect(screen.getByRole('heading', { level: 1 })).toHaveFocus();
  rerender(<VictoryModal {...props} onRetryGuestSave={retry} />);
  expect(screen.queryByText(label)).toBeNull();
});

describe('VictoryModal result lesson lifetime', () => {
  it.each(['ending', 'winner', 'game', 'hidden', 'withdrawn', 'closed'])(
    'requires a new click after the result changes (%s)',
    (change) => {
      const players = createPlayers();
      const state = createGameState(players);
      const onClose = jest.fn();
      const lobby = jest.fn();
      const result = (changed: boolean) => {
        const position = { ...state, id: changed && change === 'game' ? 'game-2' : state.id };
        const model = toVictoryViewModel(
          createGameResult(
            changed && change === 'winner' ? 2 : 1,
            changed && change === 'ending' ? 'game_completed' : 'last_player_standing'
          ),
          players,
          position
        );
        if (!model) throw new Error('Expected a visible result');
        return (
          <VictoryModal
            isOpen={!(changed && change === 'closed')}
            viewModel={
              changed && change === 'withdrawn'
                ? null
                : {
                    ...model,
                    isVisible: !(changed && change === 'hidden'),
                  }
            }
            reviewPosition={position}
            onClose={onClose}
            onReturnToLobby={lobby}
          />
        );
      };
      const open = () => fireEvent.click(screen.getByRole('button', { name: 'What happened?' }));
      const { rerender } = render(result(false));
      open();
      const dialogs = screen.getAllByRole('dialog');
      expect(dialogs).toHaveLength(2);
      rerender(result(false));
      expect(screen.getAllByRole('dialog')[1]).toBe(dialogs[1]);

      rerender(result(true));
      expect(dialogs[1]).not.toBeInTheDocument();
      rerender(result(false));
      expect(screen.getAllByRole('dialog')).toHaveLength(1);
      open();
      expect(screen.getAllByRole('dialog')).toHaveLength(2);
      expect(onClose).not.toHaveBeenCalled();
      expect(lobby).not.toHaveBeenCalled();
    }
  );

  it('removes the old explanation when a corrected raw result has no lesson', async () => {
    const players = createPlayers();
    const props = {
      isOpen: true,
      players,
      gameState: createGameState(players),
      onClose: jest.fn(),
      onReturnToLobby: jest.fn(),
    };
    const { rerender } = render(
      <VictoryModal {...props} gameResult={createGameResult(1, 'game_completed')} />
    );
    await userEvent.click(screen.getByRole('button', { name: 'What happened?' }));
    expect(screen.getAllByRole('dialog')).toHaveLength(2);
    rerender(<VictoryModal {...props} gameResult={createGameResult(1, 'timeout')} />);
    expect(screen.queryByText('What happened?')).toBeNull();
    expect(screen.getAllByRole('dialog')).toHaveLength(1);
    expect(screen.getByRole('dialog')).toContainElement(document.activeElement as HTMLElement);
    expect(props.onClose).not.toHaveBeenCalled();
  });
});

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
    expect(screen.getByText('Alice won')).toBeInTheDocument();
  });

  it('puts the winner first and marks the score that decided the game', () => {
    const players = createPlayers();
    const state = createGameState(players);
    state.territoryVictoryMinimum = 33;
    const result = createGameResult(2, 'ring_elimination');
    result.finalScore.ringsEliminated = { 1: 10, 2: 18 };
    render(
      <VictoryModal
        isOpen
        viewModel={toVictoryViewModel(result, players, state, { you: 1 })}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('You lost');
    expect(screen.getByRole('dialog')).toHaveAccessibleDescription(
      'Bob got 18 rings out of the game. The first to 18 wins.'
    );
    const [head, first, second] = screen.getAllByRole('row');
    expect(head).toHaveTextContent(/Rings out18 wins.*Territory33 wins/);
    expect(first).toHaveTextContent(/^Bob \(winner\)184$/);
    expect(second).toHaveTextContent(/^You108$/);
    expect(screen.getByText('18')).toHaveClass('font-bold');
    expect(screen.getByText('4')).not.toHaveClass('font-bold');
  });

  it('starts on the result, so a key held from the last move cannot start a new game', () => {
    const players = createPlayers();
    render(
      <VictoryModal
        isOpen
        players={players}
        gameState={createGameState(players)}
        gameResult={createGameResult(1, 'resignation')}
        onRematch={jest.fn()}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );
    expect(screen.getByRole('heading', { level: 1 })).toHaveFocus();
  });

  it.each([
    ['a win here', 1, 3],
    ['a loss here', 2, 0],
    ['no player here', undefined, 0],
  ])('drops the rings into place only for %s', (_name, you, dropping) => {
    const players = createPlayers();
    render(
      <VictoryModal
        isOpen
        viewModel={toVictoryViewModel(
          createGameResult(1, 'resignation'),
          players,
          createGameState(players),
          { you }
        )}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );
    expect(document.querySelectorAll('.result-ring-drop')).toHaveLength(dropping);
  });

  it('keeps the smaller facts of a game under "More about this game"', () => {
    const players = createPlayers([{}, { type: 'ai', username: 'Sentinel' }]);
    const state = { ...createGameState(players), isRated: true };
    render(
      <VictoryModal
        isOpen
        isSandbox
        viewModel={toVictoryViewModel(createGameResult(1, 'resignation'), players, state)}
        gameDurationMs={272_000}
        aiAverageThinkTimeMsByPlayer={{ 2: 1230 }}
        sessionRecord={{ wins: 2, losses: 1 }}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );
    const more = screen.getByText('More about this game').closest('details');
    expect(more).not.toHaveAttribute('open');
    for (const fact of [
      'BoardSmall square',
      'RatedYes',
      'Length4 min 32 s',
      'Computer’s average think1.2 s',
      'Your games so far2 won, 1 lost',
    ]) {
      expect(more).toHaveTextContent(fact);
    }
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
    const time = (seat: number) =>
      screen.getByText(`Computer ${seat}, average think`).parentElement;
    expect(time(1)).toHaveTextContent('0.8 s');
    expect(time(2)).toHaveTextContent('1.2 s');
    expect(time(3)).toHaveTextContent('0.5 s');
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
  const button = () => screen.getByRole('button', { name: /share a link|link copied/i });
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

  it('describes the game on the native share sheet', async () => {
    modal();
    const control = screen.getByRole('button', { name: 'Share a link' });
    await act(async () => {
      fireEvent.click(control);
    });
    expect(share).toHaveBeenCalledWith({
      url,
      title: 'Play RingRift',
      text: 'Try a game of RingRift against the computer.',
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
      expect(button()).toHaveTextContent(reply === 'grant' ? 'Link copied' : 'Share a link');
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
    expect(button()).toHaveTextContent('Share a link');
    expect(screen.queryByRole('textbox')).toBeNull();
  });

  it('shows a new two-second confirmation for each successful fallback', async () => {
    modal();
    share.mockRejectedValueOnce(new Error('not supported'));
    await click();
    expect(write).toHaveBeenCalledWith(url);
    expect(button()).toHaveTextContent('Link copied');
    Reflect.deleteProperty(navigator, 'share');
    act(() => {
      jest.advanceTimersByTime(1500);
    });
    await click();
    expect(write).toHaveBeenCalledTimes(2);
    act(() => {
      jest.advanceTimersByTime(1999);
    });
    expect(button()).toHaveTextContent('Link copied');
    act(() => {
      jest.advanceTimersByTime(1);
    });
    expect(button()).toHaveTextContent('Share a link');
  });

  it.each(['unavailable', 'denied'])(
    'offers manual selection when clipboard access is %s',
    async (reason) => {
      modal();
      Reflect.deleteProperty(navigator, 'share');
      if (reason === 'unavailable') Reflect.deleteProperty(navigator, 'clipboard');
      else write.mockRejectedValueOnce(new Error('denied'));
      await click();
      expect(button()).toHaveTextContent('Share a link');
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
    expect(button()).toHaveTextContent('Share a link');
    expect(screen.getByRole('textbox')).toHaveValue(url);
  });
});

describe('sandbox rematch button', () => {
  function setup(checking: boolean) {
    const players = createPlayers();
    const gameState = createGameState(players);
    const gameResult = createGameResult(1, 'ring_elimination');
    const play = jest.fn();
    const stop = jest.fn();
    const result = (pending: boolean) => (
      <VictoryModal
        isOpen
        players={players}
        gameState={gameState}
        gameResult={gameResult}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRematch={play}
        onCancelRematchCheck={pending ? stop : undefined}
      />
    );
    const view = render(result(checking));
    const change = (pending: boolean) => view.rerender(result(pending));
    const button = () => screen.getByRole('button', { name: /^(play again|stop|cancel check)$/i });
    return { button, change, play, stop };
  }

  it.each(['pointer', 'space'])(
    'does not restart play on a held %s when the check ends',
    async (input) => {
      const user = userEvent.setup();
      const { button, change, play, stop } = setup(true);
      button().focus();
      if (input === 'pointer') await user.pointer({ target: button(), keys: '[MouseLeft>]' });
      else await user.keyboard('[Space>]');
      change(false);
      expect(button()).toHaveFocus();
      if (input === 'pointer') await user.pointer({ target: button(), keys: '[/MouseLeft]' });
      else await user.keyboard('[/Space]');
      expect(play).not.toHaveBeenCalled();
      expect(stop).not.toHaveBeenCalled();
      if (input === 'pointer') await user.click(button());
      else await user.keyboard('[Space]');
      expect(play).toHaveBeenCalledTimes(1);
    }
  );

  it('keeps holding Enter from cancelling the check it just started', async () => {
    const user = userEvent.setup();
    const { button, change, play, stop } = setup(false);
    button().focus();
    await user.keyboard('[Enter>]');
    expect(play).toHaveBeenCalledTimes(1);
    change(true);
    expect(button()).toHaveFocus();
    expect(fireEvent.keyDown(button(), { key: 'Enter', repeat: true })).toBe(false);
    await user.keyboard('[/Enter]');
    expect(stop).not.toHaveBeenCalled();
    await user.keyboard('[Enter]');
    expect(stop).toHaveBeenCalledTimes(1);
  });
});

describe('VictoryModal – action buttons', () => {
  it('returns to the board', async () => {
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

    const closeButton = screen.getByRole('button', { name: 'See the board' });
    await userEvent.click(closeButton);

    expect(onClose).toHaveBeenCalled();
  });

  it('goes back to the lobby', async () => {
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

    const lobbyButton = screen.getByRole('button', { name: 'Back to lobby' });
    await userEvent.click(lobbyButton);

    expect(onReturnToLobby).toHaveBeenCalled();
  });

  it('does not start a rematch on a double tap on Back to result', () => {
    const play = jest.fn();
    const players = createPlayers();

    function Result() {
      const { playAgain } = useRematchPress(play, false);
      return (
        <VictoryModal
          isOpen
          isSandbox
          players={players}
          gameState={createGameState(players)}
          gameResult={createGameResult(2, 'timeout')}
          onReview={jest.fn(() => new Promise<never>(() => {}))}
          onRematch={playAgain}
          onClose={jest.fn()}
          onReturnToLobby={jest.fn()}
        />
      );
    }

    function tap(button: HTMLElement, time: number) {
      for (const type of ['pointerdown', 'click']) {
        const event = new MouseEvent(type, {
          bubbles: true,
          detail: 1,
          clientX: 142,
          clientY: 294,
        });
        Object.defineProperty(event, 'timeStamp', { value: time });
        fireEvent(button, event);
      }
    }

    render(<Result />);
    fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
    tap(screen.getByRole('button', { name: 'Back to result' }), 1000);
    const again = screen.getByRole('button', { name: /play again/i });
    tap(again, 1050);
    expect(play).not.toHaveBeenCalled();
    tap(again, 1500);
    expect(play).toHaveBeenCalledTimes(1);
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

    const rematchButton = screen.getByRole('button', { name: 'Play again' });
    expect(rematchButton).toBeInTheDocument();
  });

  it('requires a fresh key press to share a replay after opening the game details', async () => {
    const user = userEvent.setup();
    const players = createPlayers([{}, { type: 'ai' }]);
    const submit = jest.fn().mockResolvedValue(undefined);
    render(
      <VictoryModal
        isOpen
        isSandbox
        gameResult={createGameResult(1, 'ring_elimination')}
        players={players}
        gameState={createGameState(players)}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onSubmitForTraining={submit}
        trainingSubmission={{
          isAvailable: true,
          isSubmitting: false,
          wasSubmitted: false,
          error: null,
        }}
      />
    );
    await user.click(screen.getByText('More about this game'));
    const save = screen.getByRole('button', { name: 'Save the replay' });
    save.focus();
    for (const key of ['Enter', ' ']) {
      expect(fireEvent.keyDown(save, { key, repeat: true })).toBe(false);
    }
    expect(submit).not.toHaveBeenCalled();
    await user.keyboard('[Space]');
    expect(submit).toHaveBeenCalledTimes(1);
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
    expect(screen.getByText(/Replay saved/)).toBeInTheDocument();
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

    expect(screen.getByText(/You can still review your game here/i)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Save the replay' })).not.toBeInTheDocument();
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

    expect(screen.getByText('A draw')).toBeInTheDocument();
    expect(screen.getByText('The game ended level.')).toBeInTheDocument();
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

  function offer(expiresAt: string, isRequester = false, requestId = 'offer') {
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
          requestId,
          expiresAt,
        }}
      />
    );
  }

  it.each(['Accept', 'Decline'])('does not carry a held %s into a new offer', async (name) => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
    const { rerender } = render(offer(at(10000)));
    const answer = () => screen.getByRole('button', { name });

    await user.pointer({ target: answer(), keys: '[MouseLeft>]' });
    rerender(offer(at(30000), false, 'replacement'));
    await user.pointer({ target: answer(), keys: '[/MouseLeft]' });
    expect(respond).not.toHaveBeenCalled();

    await user.click(answer());
    expect(respond).toHaveBeenCalledTimes(1);
    expect(respond).toHaveBeenCalledWith('replacement');
  });

  it('preserves a held answer across a countdown tick on the same offer', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
    render(offer(at(30000)));
    const accept = () => screen.getByRole('button', { name: 'Accept' });
    await user.pointer({ target: accept(), keys: '[MouseLeft>]' });
    act(() => {
      jest.advanceTimersByTime(1000);
    });
    await user.pointer({ target: accept(), keys: '[/MouseLeft]' });
    expect(respond).toHaveBeenCalledTimes(1);
    expect(respond).toHaveBeenCalledWith('offer');
  });

  it.each([
    ['ask', 'Ask for a rematch'],
    ['expired', 'Ask for a rematch'],
    ['accept', 'Accept'],
    ['decline', 'Decline'],
  ])('requires a fresh key press for each rematch action (%s)', async (action, name) => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
    const request = jest.fn();
    const players = createPlayers();
    const pending = action === 'accept' || action === 'decline';
    const status = {
      isPending: true,
      isRequester: false,
      requestId: 'offer',
      expiresAt: at(pending ? 30000 : 0),
    };
    render(
      <VictoryModal
        isOpen
        players={players}
        gameState={createGameState(players)}
        gameResult={createGameResult(1, 'ring_elimination')}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        onRequestRematch={request}
        onAcceptRematch={respond}
        onDeclineRematch={respond}
        {...(action !== 'ask' && { rematchStatus: status })}
      />
    );

    const button = screen.getByRole('button', { name });
    button.focus();
    const send = pending ? respond : request;
    await user.keyboard('{Enter>}');
    expect(send).toHaveBeenCalledTimes(1);
    expect(fireEvent.keyDown(button, { key: 'Enter', repeat: true })).toBe(false);
    await user.keyboard('{/Enter}{Enter}');
    expect(send).toHaveBeenCalledTimes(2);
    expect(fireEvent.keyDown(button, { key: ' ', repeat: true })).toBe(false);
    await user.keyboard(' ');
    expect(send).toHaveBeenCalledTimes(3);
  });

  it.each([1, 999])('keeps the offer usable for the last %i ms only', (ms) => {
    render(offer(at(ms)));
    expect(screen.getByText(/^1 s left/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Decline' })).toBeEnabled();
    fireEvent.click(screen.getByRole('button', { name: 'Accept' }));
    expect(respond).toHaveBeenCalledWith('offer');
    act(() => {
      jest.advanceTimersByTime(ms);
    });
    expect(screen.getByText('The rematch offer ran out.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^(Accept|Decline)$/ })).toBeNull();
  });

  it.each(['not-a-date', '', at(0), at(-1)])('hides controls for deadline %s', (date) => {
    render(offer(date));
    expect(screen.getByText('The rematch offer ran out.')).toBeInTheDocument();
    expect(screen.queryByText(/NaN/)).toBeNull();
    expect(screen.queryByRole('button', { name: /^(Accept|Decline)$/ })).toBeNull();
  });

  it('updates the requester at second boundaries and forgets a removed deadline', () => {
    const view = render(offer(at(1500), true));
    expect(screen.getByText(/^2 s left/)).toBeInTheDocument();
    act(() => {
      jest.advanceTimersByTime(500);
    });
    expect(screen.getByText(/^1 s left/)).toBeInTheDocument();
    view.rerender(offer(''));
    expect(screen.getByText('The rematch offer ran out.')).toBeInTheDocument();
  });

  const resultTitle = () => screen.getByRole('heading', { level: 1 });

  it('returns focus to the result when the focused rematch reply expires', () => {
    render(offer(at(500)));
    screen.getByRole('button', { name: 'Decline' }).focus();
    act(() => jest.advanceTimersByTime(500));
    act(() => jest.runAllTicks());
    expect(resultTitle()).toHaveFocus();
    expect(respond).not.toHaveBeenCalled();
  });

  it('keeps focus on the same rematch offer but never transfers a press to its replacement', async () => {
    const user = userEvent.setup({ advanceTimers: jest.advanceTimersByTime });
    const { rerender } = render(offer(at(10000)));
    const accept = () => screen.getByRole('button', { name: 'Accept' });
    accept().focus();
    rerender(offer(at(15000)));
    act(() => jest.runAllTicks());
    expect(accept()).toHaveFocus();

    await user.keyboard('[Space>]');
    rerender(offer(at(15000), false, 'next'));
    act(() => jest.runAllTicks());
    await user.keyboard('[/Space]');
    expect(respond).not.toHaveBeenCalled();
    expect(resultTitle()).toHaveFocus();
    await user.click(accept());
    expect(respond).toHaveBeenCalledWith('next');
  });

  it('returns focus to the result when the rematch request button disappears', () => {
    const { rerender } = render(offer(at(0)));
    screen.getByRole('button', { name: 'Ask for a rematch' }).focus();
    rerender(offer(at(10000)));
    act(() => jest.runAllTicks());
    expect(resultTitle()).toHaveFocus();
  });

  it('leaves another control focused when a rematch offer changes', () => {
    const { rerender } = render(offer(at(10000)));
    const other = screen.getByRole('button', { name: 'Back to lobby' });
    other.focus();
    rerender(offer(at(20000), false, 'next'));
    act(() => jest.runAllTicks());
    expect(other).toHaveFocus();
  });

  it('keeps a covering dialog focused and repairs its return when a rematch expires', () => {
    render(offer(at(500)));
    screen.getByRole('button', { name: 'Accept' }).focus();
    const help = render(
      <Dialog isOpen ariaLabel="Controls" onClose={jest.fn()}>
        <button>Close controls</button>
      </Dialog>
    );
    const close = screen.getByRole('button', { name: 'Close controls' });
    expect(close).toHaveFocus();
    act(() => jest.advanceTimersByTime(500));
    act(() => jest.runAllTicks());
    expect(close).toHaveFocus();
    help.unmount();
    expect(resultTitle()).toHaveFocus();
  });

  it('returns focus to the result when the destination of an open rematch changes', () => {
    const players = createPlayers();
    const open = jest.fn();
    const result = (gameId: string) => (
      <VictoryModal
        isOpen
        players={players}
        gameState={createGameState(players)}
        gameResult={createGameResult(1, 'ring_elimination')}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
        availableRematch={{ gameId, open }}
      />
    );
    const { rerender } = render(result('previous'));
    screen.getByRole('button', { name: 'Open rematch' }).focus();
    rerender(result('replacement'));
    act(() => jest.runAllTicks());
    expect(resultTitle()).toHaveFocus();
    expect(open).not.toHaveBeenCalled();
  });

  it('does not schedule a focus return into a closed result', () => {
    const view = render(offer(at(5000)));
    screen.getByRole('button', { name: 'Decline' }).focus();
    view.unmount();
    expect(jest.getTimerCount()).toBe(0);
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
    expect(renders[0]).toContain('3 s left');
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

    expect(screen.getByText('Rematch on. Joining the new game…')).toBeInTheDocument();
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

    expect(screen.getByText('The rematch was declined.')).toBeInTheDocument();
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

    expect(screen.getByText('The rematch offer ran out.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Ask for a rematch' })).toBeInTheDocument();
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

    expect(screen.getByText('OpponentPlayer wants a rematch.')).toBeInTheDocument();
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

    expect(screen.getByText('Rematch offered. Waiting for an answer…')).toBeInTheDocument();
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

    expect(screen.getByRole('button', { name: 'Ask for a rematch' })).toBeInTheDocument();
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
    await userEvent.click(screen.getByRole('button', { name: 'See the board' }));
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
  expect(await screen.findByText(/board before the first move/i)).toBeInTheDocument();
  expect(screen.queryByText('Back to the game')).not.toBeInTheDocument();
  await user.click(screen.getByLabelText('Step forward'));
  expect(screen.getByTestId('review-step')).toHaveTextContent('Alice placed 2 rings on d5.');
  expect(screen.getByLabelText('Move scrubber')).toHaveValue('1');
  await user.keyboard('{Escape}');
  expect(await screen.findByText('Alice won')).toBeInTheDocument();
  expect(onClose).not.toHaveBeenCalled();
  expect(load).toHaveBeenCalledTimes(1);
});

it.each(['recording', 'result'] as const)(
  'does not reopen an old review when the %s becomes available again',
  async (withdrawn) => {
    const players = createPlayers();
    const game = createGameState(players);
    const model = toVictoryViewModel(createGameResult(1, 'ring_elimination'), players, game);
    if (!model) throw new Error('Expected a visible game result');
    const original = jest.fn((_signal: AbortSignal) => new Promise<never>(() => {}));
    const latest = jest.fn().mockResolvedValue({
      moves: [{ player: 1, type: 'skip_placement' }],
      boardAt: () => game.board,
    });
    const result = (available: boolean, load: GameReviewLoader) => (
      <VictoryModal
        isOpen
        viewModel={{ ...model, isVisible: available || withdrawn !== 'result' }}
        onReview={available || withdrawn !== 'recording' ? load : undefined}
        onClose={jest.fn()}
        onReturnToLobby={jest.fn()}
      />
    );
    const page = render(result(true, original));
    const review = () => screen.getByRole('button', { name: 'Review game' });
    fireEvent.click(review());
    const signal = original.mock.calls[0][0];

    // Ordinary parent updates should leave an open read alone.
    page.rerender(result(true, latest));
    expect(signal.aborted).toBe(false);
    expect(latest).not.toHaveBeenCalled();

    page.rerender(result(false, latest));
    expect(signal.aborted).toBe(true);
    page.rerender(result(true, latest));
    expect(original).toHaveBeenCalledTimes(1);
    expect(latest).not.toHaveBeenCalled();
    fireEvent.click(review());
    expect(latest).toHaveBeenCalledTimes(1);
    expect(await screen.findByTestId('review-step')).toBeVisible();
  }
);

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
  expect(await screen.findByText(/board before the first move/i)).toBeInTheDocument();
  await user.click(screen.getByRole('button', { name: 'Back to result' }));
  expect(await screen.findByText('Alice won')).toBeInTheDocument();
});
