import userEvent from '@testing-library/user-event';
import React from 'react';
import { act, render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import '@testing-library/jest-dom';
import { MemoryRouter } from 'react-router-dom';
import * as announcements from '../../src/client/components/ScreenReaderAnnouncer';
import * as persistence from '../../src/client/hooks/useSandboxPersistence';
import * as sounds from '../../src/client/hooks/useGameSoundEffects';
import * as scenarios from '../../src/client/hooks/useSandboxScenarios';
import * as sidebar from '../../src/client/components/sandbox/SandboxGameTools';
import * as picker from '../../src/client/components/ScenarioPickerModal';
import { serializeGameState } from '../../src/shared/engine/contracts/serialization';
import { rulesForNewGame } from '../../src/shared/engine/standardRules';
import type { RulesOptions } from '../../src/shared/types/game';
import * as telemetry from '../../src/client/sandbox/sandboxRulesUxTelemetry';
import { toast, Toaster } from 'react-hot-toast';
import { getReplayService } from '../../src/client/services/ReplayService';
import { recordSandboxAiDiagnostics } from '../../src/client/sandbox/sandboxAiDiagnostics';
import type { StoreGameResponse } from '../../src/client/types/replay';
import { createTestGameState, createTestMove, createTestPlayer } from '../utils/fixtures';
import { SandboxGameHost } from '../../src/client/pages/SandboxGameHost';
import { UNCONFIRMED_ONLINE_GAME } from '../../src/client/hooks/useSandboxGameLifecycle';
import { ClientSandboxEngine } from '../../src/client/sandbox/ClientSandboxEngine';
import { useSandbox } from '../../src/client/contexts/SandboxContext';
import { useAuth } from '../../src/client/contexts/AuthContext';
import { useSandboxInteractions } from '../../src/client/hooks/useSandboxInteractions';
import { checkOpponents } from '../../src/client/utils/aiOpponent';
import { gameApi, UnconfirmedGameCreation } from '../../src/client/services/api';
import { useFirstTimePlayer } from '../../src/client/hooks/useFirstTimePlayer';

jest.mock('../../src/client/utils/aiOpponent', () => ({
  ...jest.requireActual('../../src/client/utils/aiOpponent'),
  checkOpponents: jest.fn(),
}));

jest.mock('../../src/client/contexts/SandboxContext', () => ({
  useSandbox: jest.fn(),
}));

jest.mock('../../src/client/contexts/AuthContext', () => ({
  useAuth: jest.fn(),
}));

jest.mock('../../src/client/hooks/useSandboxInteractions', () => ({
  useSandboxInteractions: jest.fn(),
}));

jest.mock('../../src/client/services/api', () => ({
  GameAccountChangedError: jest.requireActual('../../src/client/services/api')
    .GameAccountChangedError,
  UnconfirmedGameCreation: jest.requireActual('../../src/client/services/api')
    .UnconfirmedGameCreation,
  gameApi: {
    createGame: jest.fn(),
  },
}));

jest.mock('../../src/client/hooks/useFirstTimePlayer', () => ({
  useFirstTimePlayer: jest.fn(() => ({
    shouldShowWelcome: false,
    markWelcomeSeen: jest.fn(),
    markGameCompleted: jest.fn(),
    isFirstTimePlayer: false,
    state: {
      seenTutorialPhases: [],
      tutorialHintsEnabled: false,
      hasCompletedFirstGame: false,
      hasSeenWelcome: false,
    },
    markPhaseHintSeen: jest.fn(),
    setTutorialHintsEnabled: jest.fn(),
  })),
}));

const mockedUseSandbox = useSandbox as jest.MockedFunction<typeof useSandbox>;
const mockedUseAuth = useAuth as jest.MockedFunction<typeof useAuth>;
const mockedUseSandboxInteractions = useSandboxInteractions as jest.MockedFunction<
  typeof useSandboxInteractions
>;
const mockedUseFirstTimePlayer = useFirstTimePlayer as jest.MockedFunction<
  typeof useFirstTimePlayer
>;

let sandboxValue: any;

/** The final position stays up for a moment. A key press skips to the result. */
const skipToResult = () => {
  for (let i = 0; i < 2; i++) {
    fireEvent.keyDown(document.body, { key: 'Enter' });
    fireEvent.keyUp(document.body, { key: 'Enter' });
  }
};

describe('SandboxGameHost', () => {
  beforeEach(() => {
    jest.clearAllMocks();
    jest.mocked(checkOpponents).mockResolvedValue('service');

    mockedUseFirstTimePlayer.mockReturnValue({
      shouldShowWelcome: false,
      markWelcomeSeen: jest.fn(),
      markGameCompleted: jest.fn(),
      isFirstTimePlayer: false,
      state: {
        seenTutorialPhases: [],
        tutorialHintsEnabled: false,
        hasCompletedFirstGame: false,
        hasSeenWelcome: false,
      },
      markPhaseHintSeen: jest.fn(),
      setTutorialHintsEnabled: jest.fn(),
    } as any);

    mockedUseAuth.mockReturnValue({
      user: { id: 'user-1' },
      isLoading: false,
      login: jest.fn(),
      register: jest.fn(),
      logout: jest.fn(),
      updateUser: jest.fn(),
    } as any);

    sandboxValue = {
      config: {
        numPlayers: 2,
        boardType: 'square8',
        playerTypes: ['human', 'ai', 'ai', 'ai'],
        aiDifficulties: [5, 5, 5, 5],
      },
      setConfig: jest.fn(),
      setSandboxMode: jest.fn(),
      isConfigured: false,
      setIsConfigured: jest.fn(),
      backendSandboxError: null,
      setBackendSandboxError: jest.fn(),
      sandboxEngine: null,
      sandboxChoiceResolverRef: { current: null },
      sandboxPendingChoice: null,
      setSandboxPendingChoice: jest.fn(),
      sandboxCaptureChoice: null,
      setSandboxCaptureChoice: jest.fn(),
      sandboxCaptureTargets: [],
      setSandboxCaptureTargets: jest.fn(),
      sandboxLastProgressAt: null,
      setSandboxLastProgressAt: jest.fn(),
      sandboxStallWarning: null,
      setSandboxStallWarning: jest.fn(),
      sandboxStateVersion: 0,
      setSandboxStateVersion: jest.fn(),
      sandboxDiagnosticsEnabled: false,
      developerToolsEnabled: false,
      setDeveloperToolsEnabled: jest.fn(),
      initLocalSandboxEngine: jest.fn(),
      getSandboxGameState: jest.fn().mockReturnValue(null),
      resetSandboxEngine: jest.fn(),
    } as any;

    mockedUseSandbox.mockReturnValue(sandboxValue);

    mockedUseSandboxInteractions.mockReturnValue({
      ringToLeave: { shown: undefined, canChoose: false, now: () => ({}), next: () => {} },
      handleCellClick: jest.fn(),
      handleCellDoubleClick: jest.fn(),
      handleCellContextMenu: jest.fn(),
      recoveryChoices: [],
      maybeRunSandboxAiIfNeeded: jest.fn(),
    } as any);
  });

  describe('sandbox seat perspective', () => {
    afterEach(() => {
      jest.restoreAllMocks();
      sessionStorage.removeItem('ringrift_sandbox_session_record');
    });

    const opening = { current: null as ReturnType<typeof createTestGameState> | null };
    beforeEach(() => {
      opening.current = null;
      jest.spyOn(persistence, 'useSandboxPersistence').mockReturnValue({
        autoSaveGames: false,
        setAutoSaveGames: jest.fn(),
        gameSaveStatus: 'idle',
        pendingLocalGames: 0,
        syncState: null,
        initialGameStateRef: opening,
        gameSavedRef: { current: false },
        cloneInitialGameState: (state) => state,
      });
    });

    function finishGame(
      kinds: readonly ('ai' | 'human')[],
      currentPlayer: number,
      winner?: number,
      reason = winner === undefined ? 'draw' : 'ring_elimination',
      history?: 'retained' | 'missing',
      rulesOptions?: RulesOptions
    ) {
      const sound = jest.spyOn(sounds, 'useGameSoundEffects').mockImplementation(() => {});
      const announce = jest
        .spyOn(announcements, 'useGameStateAnnouncements')
        .mockImplementation(() => {});
      const players = kinds.map((type, index) => createTestPlayer(index + 1, { type }));
      const active = createTestGameState({
        players,
        currentPlayer,
        maxPlayers: players.length,
        ...(rulesOptions && { rulesOptions }),
      });
      if (history === 'retained') opening.current = active;
      const result = {
        reason,
        winner,
        finalScore: {
          territorySpaces: {},
          ringsEliminated: winner === undefined ? {} : { [winner]: 18 },
          ringsRemaining: {},
        },
      };
      const engine = {
        getGameState: jest.fn(() => active),
        getGameEndExplanation: () => null,
        getVictoryResult: jest.fn<typeof result | null, []>(() => null),
        getValidMoves: () => [],
        getLpsTrackingState: () => undefined,
      };
      sandboxValue.sandboxEngine = engine;
      sandboxValue.isConfigured = true;
      const host = (path = '/sandbox') => (
        <MemoryRouter initialEntries={[path]}>
          <SandboxGameHost />
        </MemoryRouter>
      );
      const { rerender, unmount } = render(host());
      const turnSeat = sound.mock.calls.at(-1)?.[0].myPlayerNumber;
      const isYourTurn = announce.mock.calls.at(-1)?.[0].isYourTurn;
      engine.getGameState.mockReturnValue({
        ...active,
        gameStatus: 'completed',
        ...(reason === 'timeout' && { currentPhase: 'game_over' as const, winner }),
        moveHistory: history ? [{ ...createTestMove(), type: 'place_ring' }] : [],
      });
      engine.getVictoryResult.mockReturnValue(result);
      sandboxValue.sandboxStateVersion++;
      rerender(host());
      skipToResult();
      return {
        sound,
        announce,
        turnSeat,
        isYourTurn,
        unmount,
        refresh: () => rerender(host()),
        remount: (path?: string) => render(host(path)),
      };
    }

    it('keeps turn announcements silent during practice setup', () => {
      const announce = jest
        .spyOn(announcements, 'useGameStateAnnouncements')
        .mockImplementation(() => {});
      render(
        <MemoryRouter>
          <SandboxGameHost />
        </MemoryRouter>
      );
      expect(announce).toHaveBeenCalled();
      expect(announce.mock.calls.at(-1)?.[0].currentPlayerName).toBeUndefined();
      expect(announce.mock.calls.at(-1)?.[0].isYourTurn).toBeUndefined();
    });

    it('retires the live turn announcement when practice ends', () => {
      const { announce, isYourTurn } = finishGame(['ai', 'human'], 2, 2);
      expect(isYourTurn).toBe(true);
      const ending = announce.mock.calls.at(-1)?.[0];
      expect(ending?.isGameOver).toBe(true);
      expect(ending?.isYourTurn).toBeUndefined();
      expect(ending?.phase).toBeUndefined();
    });

    it.each([
      ['timeout', 1, 'Game over. TestPlayer1 won on time.'],
      ['resignation', 1, 'Game over. TestPlayer1 won by resignation.'],
      ['draw', undefined, 'Game over. The game ended in a draw.'],
      ['abandonment', undefined, 'Game over. The game was abandoned.'],
      ['game_completed', undefined, 'Game over. The game ended in a structural stalemate.'],
      ['ring_elimination', 2, 'Victory! You won the game by ring elimination!'],
      ['territory_control', 2, 'Victory! You won the game by territory control!'],
      ['last_player_standing', 1, 'Game over. TestPlayer1 won as last player standing.'],
    ] as const)('announces the recorded practice ending for %s', (reason, winner, expected) => {
      const { announce } = finishGame(['ai', 'human'], 2, winner, reason);
      const ending = announce.mock.calls.at(-1)?.[0];
      expect(ending?.isGameOver).toBe(true);
      if (!ending?.victoryCondition) throw new Error('Missing game ending');
      expect(
        announcements.GameAnnouncements.victory(
          ending.winnerName,
          ending.victoryCondition,
          ending.isWinner ?? false
        )
      ).toBe(expected);
    });

    it('retires a stale practice review when the recorded placement changes under the same result', async () => {
      const { refresh } = finishGame(['human', 'ai'], 1, 2, 'timeout');
      const engine = sandboxValue.sandboxEngine;
      const id = engine.getGameState().id;
      const restore = async (x: number) => {
        const recording = new ClientSandboxEngine({
          config: { boardType: 'square8', numPlayers: 2, playerKinds: ['human', 'ai'] },
          interactionHandler: { requestChoice: jest.fn() },
        });
        expect(await recording.tryPlaceRings({ x, y: 3 }, 1)).toBe(true);
        expect(recording.forfeitOnTime(1)).toBe(true);
        engine.getGameState.mockReturnValue({ ...recording.getGameState(), id });
        engine.getVictoryResult.mockReturnValue(recording.getVictoryResult());
        engine.getStateAtMoveIndex = (step: number) => {
          const frame = recording.getStateAtMoveIndex(step);
          return frame && { ...frame, id };
        };
        sandboxValue.sandboxStateVersion++;
        refresh();
      };
      await restore(3);
      fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
      fireEvent.click(await screen.findByRole('button', { name: 'Step forward' }));
      expect(screen.getByTestId('review-step')).toHaveTextContent('d5');
      await restore(3);
      expect(screen.getByTestId('review-step')).toHaveTextContent('d5');
      await restore(4);
      expect(screen.queryByTestId('review-step')).toBeNull();
      fireEvent.click(screen.getByRole('button', { name: 'Try again' }));
      fireEvent.click(await screen.findByRole('button', { name: 'Step forward' }));
      expect(screen.getByTestId('review-step')).toHaveTextContent('e5');
    });

    it('brings the final board into view only when requested', async () => {
      const user = userEvent.setup();
      finishGame(['human', 'ai'], 1, 2, 'timeout');
      const board = screen.getByTestId('board-view');
      const show = jest.fn();
      board.scrollIntoView = show;
      await user.keyboard('{Escape}');
      expect(show).not.toHaveBeenCalled();
      await user.click(screen.getByRole('button', { name: 'See the result' }));
      // The return button is at a different position in the reopened dialog.
      await user.pointer({
        target: screen.getByRole('button', { name: 'See the board' }),
        coords: { clientX: 230, clientY: 445 },
        keys: '[MouseLeft]',
      });
      expect(show).toHaveBeenCalledTimes(1);
      expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
    });

    it('reopens the finished board result and review without a rematch', async () => {
      const user = userEvent.setup();
      finishGame(['human', 'ai'], 1, 2, 'timeout');
      const engine = sandboxValue.sandboxEngine;
      engine.getStateAtMoveIndex = (step: number) => (step === 0 ? engine.getGameState() : null);
      const showResult = () => screen.getByRole('button', { name: 'See the result' });
      expect(screen.queryByRole('button', { name: 'See the result' })).toBeNull();
      await user.click(screen.getByText('See the board'));
      expect(showResult()).toHaveFocus();
      expect(fireEvent.keyDown(showResult(), { key: 'Enter', repeat: true })).toBe(false);
      expect(screen.queryByRole('dialog')).toBeNull();
      await user.keyboard('{Enter}');
      expect(screen.queryByRole('button', { name: 'See the result' })).toBeNull();
      await user.click(screen.getByRole('button', { name: 'Review game' }));
      expect(await screen.findByTestId('review-step')).toHaveTextContent(
        'Player 1 ran out of time before the first move. Player 2 won.'
      );
      // Review game and Back to result are separate presses at different locations.
      await user.pointer({
        target: screen.getByText('Back to result'),
        coords: { clientX: 230, clientY: 445 },
        keys: '[MouseLeft]',
      });
      expect(screen.getByRole('button', { name: 'Review game' })).toBeVisible();
      await user.keyboard('{Escape}');
      expect(showResult()).toHaveFocus();
      expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
      expect(sandboxValue.resetSandboxEngine).not.toHaveBeenCalled();
    });

    it('keeps the result reachable after cancelling Play again from the board', async () => {
      const user = userEvent.setup();
      finishGame(['human', 'ai'], 1, 1);
      await user.click(screen.getByText('See the board'));
      let finish!: () => void;
      jest.mocked(checkOpponents).mockReturnValueOnce(
        new Promise<'service'>((resolve) => {
          finish = () => resolve('service');
        })
      );
      // These are two deliberate presses at different points on the screen.
      await user.pointer({
        target: screen.getByRole('button', { name: 'Play again' }),
        coords: { clientX: 200, clientY: 450 },
        keys: '[MouseLeft]',
      });
      expect(screen.queryByRole('button', { name: 'See the result' })).toBeNull();
      // Cancel scrolls the guide under the finger. A second tap must not restart the game.
      await tapResult(screen.getByRole('button', { name: 'Cancel check' }), 1000);
      await tapResult(screen.getByRole('button', { name: 'Play again' }), 1080);
      expect(checkOpponents).toHaveBeenCalledTimes(1);
      await user.click(screen.getByRole('button', { name: 'See the result' }));
      await act(async () => finish());
      expect(screen.getByRole('dialog')).toBeVisible();
      expect(checkOpponents).toHaveBeenCalledTimes(1);
      expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
    });

    it('reopens the same draw from the board without inventing a review', async () => {
      const user = userEvent.setup();
      const { refresh } = finishGame(['human', 'ai', 'human'], 1);
      const first = screen.getByRole('dialog').textContent;
      await user.keyboard('{Escape}');
      const reopen = screen.getByRole('button', { name: 'See the result' });
      refresh();
      await user.click(reopen);
      expect(screen.getByRole('dialog').textContent).toBe(first);
      expect(screen.queryByRole('button', { name: 'Review game' })).toBeNull();
      expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
    });

    it('reviews the result when the opening clock expires without a move', async () => {
      finishGame(['human', 'ai'], 1, 2, 'timeout');
      const engine = sandboxValue.sandboxEngine;
      engine.getStateAtMoveIndex = (step: number) => (step === 0 ? engine.getGameState() : null);
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Review game' }));
      });
      expect(screen.getByTestId('review-step')).toHaveTextContent(
        'Player 1 ran out of time before the first move. Player 2 won.'
      );
    });

    it('does not offer an empty review for an unrelated ending', () => {
      finishGame(['human', 'ai'], 1, 2, 'ring_elimination');
      expect(screen.queryByRole('button', { name: 'Review game' })).toBeNull();
    });

    it('requires the departure moves when a multiplayer game records timeouts', () => {
      finishGame(['human', 'human', 'human'], 3, 3, 'timeout', undefined, {
        departureProtocol: 'play-on-v1',
      });
      expect(screen.queryByRole('button', { name: 'Review game' })).toBeNull();
    });

    describe('preset links from a finished game', () => {
      function openPreset(preset: string) {
        const previous = finishGame(['human', 'ai'], 1, 1);
        previous.unmount();
        let finish!: () => void;
        jest.mocked(checkOpponents).mockReturnValueOnce(
          new Promise<'service'>((resolve) => {
            finish = () => resolve('service');
          })
        );
        previous.remount('/sandbox?preset=' + preset);
        return finish;
      }

      it('replaces the old result with a guided local practice board without a service check', async () => {
        const previous = finishGame(['human', 'ai'], 1, 1);
        previous.unmount();
        sandboxValue.initLocalSandboxEngine.mockImplementation(() => {
          const current = createTestGameState({ currentPlayer: 1 });
          sandboxValue.sandboxEngine = {
            ...sandboxValue.sandboxEngine,
            getGameState: () => current,
            getVictoryResult: () => null,
            configureOpponents: jest.fn(),
          };
          return sandboxValue.sandboxEngine;
        });
        previous.remount('/sandbox?preset=learn-basics');
        expect(screen.queryByRole('dialog')).toBeNull();
        await waitFor(() => expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1));
        expect(checkOpponents).not.toHaveBeenCalled();
        expect(sandboxValue.sandboxEngine.configureOpponents).toHaveBeenCalledWith(
          true,
          'best_of_2'
        );
        expect(screen.queryByRole('dialog')).toBeNull();
        expect(sandboxValue.setSandboxMode).toHaveBeenCalledWith('beginner');
        expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
        expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledWith(
          expect.objectContaining({ boardType: 'square8', aiDifficulties: [2, 2] })
        );
      });

      it('can decline an offline preset and return to the previous result', async () => {
        const user = userEvent.setup();
        const previous = finishGame(['human', 'ai'], 1, 1);
        previous.unmount();
        const savedFetch = global.fetch;
        global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
        try {
          jest
            .mocked(checkOpponents)
            .mockImplementationOnce(
              jest.requireActual('../../src/client/utils/aiOpponent').checkOpponents
            );
          previous.remount('/sandbox?preset=hex8-1h-1ai');
          const cancel = await screen.findByRole('button', { name: 'Cancel new game' });
          await user.click(cancel);
          expect(cancel).not.toBeInTheDocument();
          expect(await screen.findByRole('dialog', { name: 'You won' })).toBeVisible();
          expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
          expect(gameApi.createGame).not.toHaveBeenCalled();
        } finally {
          global.fetch = savedFetch;
        }
      });

      it('restores the result on cancellation and ignores the late check', async () => {
        const finish = openPreset('hex8-1h-1ai');
        await waitFor(() => expect(checkOpponents).toHaveBeenCalledTimes(1));
        expect(checkOpponents).toHaveBeenCalledWith(
          'hex8',
          2,
          [5],
          false,
          expect.any(AbortSignal),
          'preset'
        );
        expect(screen.queryByRole('dialog')).toBeNull();
        fireEvent.click(screen.getByRole('button', { name: /cancel check/i }));
        expect(screen.getByRole('dialog')).toBeVisible();
        await act(async () => {
          finish();
        });
        expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
      });

      it('leaves the result open for an unrecognized preset', async () => {
        const previous = finishGame(['human', 'ai'], 1, 1);
        previous.unmount();
        previous.remount('/sandbox?preset=unknown');
        const result = screen.getByRole('dialog');
        await act(() => Promise.resolve());
        expect(screen.getByRole('dialog')).toBe(result);
        expect(checkOpponents).not.toHaveBeenCalled();
      });
    });

    it('keeps a finished game open on Escape from a failed opponent check', async () => {
      const oldFetch = global.fetch;
      const prototype = HTMLDialogElement.prototype;
      const original = Object.getOwnPropertyDescriptor(prototype, 'showModal');
      Object.defineProperty(prototype, 'showModal', {
        configurable: true,
        value() {
          throw new DOMException('Blocked', 'InvalidStateError');
        },
      });
      global.fetch = jest.fn().mockRejectedValue(new TypeError('offline'));
      try {
        finishGame(['human', 'ai'], 1, 1, 'ring_elimination');
        const dialog = screen.getByRole('dialog');
        const again = () => within(dialog).getByRole('button', { name: 'Play again' });
        again().focus();
        jest
          .mocked(checkOpponents)
          .mockImplementationOnce(
            jest.requireActual('../../src/client/utils/aiOpponent').checkOpponents
          );
        fireEvent.click(again());
        const prompt = await screen.findByText('Try again');
        expect(screen.getByRole('button', { name: 'Cancel rematch' })).toBeVisible();
        expect(prompt).toHaveFocus();
        await act(async () => {
          fireEvent.keyDown(prompt, { key: 'Escape' });
        });
        expect(screen.queryByText('Try again')).toBeNull();
        expect(dialog).toBeVisible();
        expect(again()).toHaveFocus();
        expect(checkOpponents).toHaveBeenCalledTimes(1);
        expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
        expect(gameApi.createGame).not.toHaveBeenCalled();
      } finally {
        global.fetch = oldFetch;
        if (original) Object.defineProperty(prototype, 'showModal', original);
        else Reflect.deleteProperty(prototype, 'showModal');
      }
    });

    it.each(['Start the guided game', 'Start game'])(
      'keeps a repeated %s tap off the opening board',
      async (label) => {
        mockedUseAuth.mockReturnValue({ ...mockedUseAuth(), user: null });
        const host = () => (
          <MemoryRouter initialEntries={['/sandbox']}>
            <SandboxGameHost />
          </MemoryRouter>
        );
        const { rerender } = render(host());
        const press = (type: string, time: number) =>
          Object.defineProperty(
            new MouseEvent(type, { clientX: 138, clientY: 318, detail: 1, bubbles: true }),
            'timeStamp',
            { value: time }
          );
        const start = screen.getByRole('button', { name: label });
        await act(async () => {
          fireEvent(start, press('click', 1000));
        });
        expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
        const state = createTestGameState();
        sandboxValue.isConfigured = true;
        sandboxValue.sandboxEngine = {
          getGameState: () => state,
          getGameEndExplanation: () => null,
          getVictoryResult: () => null,
          getValidMoves: () => [],
          getLpsTrackingState: () => undefined,
        };
        rerender(host());
        const board = screen.getByTestId('board-view');
        const move = jest.fn();
        board.addEventListener('click', move);
        fireEvent(board, press('pointerdown', 1140));
        fireEvent(board, press('click', 1190));
        expect(move).not.toHaveBeenCalled();
        fireEvent(board, press('pointerdown', 1580));
        fireEvent(board, press('click', 1620));
        expect(move).toHaveBeenCalledTimes(1);
      }
    );

    async function tapResult(button: HTMLElement, time: number) {
      await act(async () => {
        for (const type of ['pointerdown', 'click']) {
          const event = new MouseEvent(type, {
            clientX: 230,
            clientY: 445,
            detail: 1,
            bubbles: true,
          });
          fireEvent(button, Object.defineProperty(event, 'timeStamp', { value: time }));
        }
      });
    }

    it.each([
      ['See the board', 'Play again'],
      ['Change the game', 'Start the guided game'],
    ])('does not start another game on a repeated %s tap', async (leave, start) => {
      mockedUseAuth.mockReturnValue({ ...mockedUseAuth(), user: null });
      const { refresh } = finishGame(['human', 'ai'], 1, 2, 'timeout');
      await tapResult(screen.getByRole('button', { name: leave }), 1000);
      if (leave === 'Change the game') {
        expect(sandboxValue.resetSandboxEngine).toHaveBeenCalled();
        sandboxValue.sandboxEngine = null;
        sandboxValue.isConfigured = false;
        refresh();
      }

      const launch = screen.getByRole('button', { name: start });
      await tapResult(launch, 1120);
      expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
      await tapResult(launch, 1600);
      expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
    });

    it.each(['Review game', 'Play again'])(
      'does not select %s on a second tap of See the result',
      async (action) => {
        finishGame(['human', 'ai'], 1, 2, 'timeout');
        const engine = sandboxValue.sandboxEngine;
        engine.getStateAtMoveIndex = (step: number) => (step === 0 ? engine.getGameState() : null);
        await userEvent.setup().keyboard('{Escape}');
        await tapResult(screen.getByRole('button', { name: 'See the result' }), 1000);

        const result = screen.getByTestId('victory-modal');
        const button = within(result).getByRole('button', { name: action });
        await tapResult(button, 1120);
        expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
        expect(screen.queryByTestId('review-step')).toBeNull();
        expect(result).toBeVisible();

        await tapResult(button, 1600);
        if (action === 'Review game') {
          expect(await screen.findByTestId('review-step')).toBeVisible();
        } else {
          expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
        }
      }
    );

    it.each(['result', 'board'])(
      'keeps a repeated Play again tap off the fresh board from the %s',
      async (from) => {
        const { refresh } = finishGame(['human', 'ai'], 1, 2, 'timeout');
        if (from === 'board') await userEvent.setup().keyboard('{Escape}');
        const actions = from === 'result' ? within(screen.getByRole('dialog')) : screen;
        const play = actions.getByRole('button', { name: /^Play again$/i });
        const spot = { clientX: 180, clientY: 320, detail: 1 };
        // Pin the gesture interval independently of how long React takes to render.
        const press = (type: string, clientX: number, time: number) =>
          Object.defineProperty(
            new MouseEvent(type, { ...spot, clientX, bubbles: true }),
            'timeStamp',
            { value: time }
          );
        await act(async () => {
          fireEvent(play, press('click', 180, 1000));
        });
        expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);

        const engine = sandboxValue.sandboxEngine;
        engine.getGameState.mockReturnValue(createTestGameState());
        engine.getVictoryResult.mockReturnValue(null);
        sandboxValue.sandboxEngine = { ...engine };
        sandboxValue.sandboxStateVersion++;
        refresh();
        const board = screen.getByTestId('board-view');
        const move = jest.fn();
        const touch = jest.fn();
        board.addEventListener('click', move);
        board.addEventListener('touchstart', touch);
        const tap = (clientX: number) => {
          const point = { ...spot, clientX };
          fireEvent(board, press('pointerdown', clientX, 1130));
          fireEvent.touchStart(board, { touches: [point] });
          fireEvent.touchEnd(board);
          fireEvent.click(board, point);
        };

        tap(182);
        expect(move).not.toHaveBeenCalled();
        expect(touch).not.toHaveBeenCalled();
        fireEvent.click(board, { detail: 0 });
        expect(move).toHaveBeenCalledTimes(1);
        tap(240);
        expect(move).toHaveBeenCalledTimes(2);
        expect(touch).toHaveBeenCalledTimes(1);
      }
    );

    describe('Play again from the final board', () => {
      async function startCheck() {
        const user = userEvent.setup();
        finishGame(['human', 'ai'], 1, 1);
        await user.click(screen.getByText('See the board'));
        const play = screen.getByRole('button', { name: 'Play again' });
        let finish!: (reply: 'service' | null) => void;
        jest.mocked(checkOpponents).mockReturnValueOnce(
          new Promise<'service' | null>((resolve) => {
            finish = resolve;
          })
        );
        play.focus();
        await user.keyboard('{Enter}');
        const cancel = screen.getByRole('button', { name: 'Cancel check' });
        return { user, play, cancel, finish };
      }

      it('requires an intentional key press even before the first focus handoff', async () => {
        const user = userEvent.setup();
        finishGame(['human', 'ai'], 1, 1);
        await user.click(screen.getByText('See the board'));
        const play = screen.getByRole('button', { name: 'Play again' });
        play.focus();
        expect(fireEvent.keyDown(play, { key: 'Enter', repeat: true })).toBe(false);
        expect(checkOpponents).not.toHaveBeenCalled();
        await user.keyboard('[Space]');
        expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
      });

      it('moves focus to cancellation and back without repeating either action', async () => {
        const { user, play, cancel, finish } = await startCheck();
        expect(cancel).toHaveFocus();
        expect(play).toBeDisabled();
        expect(fireEvent.keyDown(cancel, { key: 'Enter', repeat: true })).toBe(false);
        await user.keyboard('{Enter}');
        expect(play).toHaveFocus();
        expect(play).toBeEnabled();
        expect(fireEvent.keyDown(play, { key: 'Enter', repeat: true })).toBe(false);
        await act(async () => finish('service'));
        expect(checkOpponents).toHaveBeenCalledTimes(1);
        expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
      });

      it('allows a fresh retry after failure but ignores a held key', async () => {
        const { user, play, finish } = await startCheck();
        await user.keyboard('[Space>]');
        await act(async () => finish(null));
        expect(play).toHaveFocus();
        await user.keyboard('[/Space]');
        expect(fireEvent.keyDown(play, { key: 'Enter', repeat: true })).toBe(false);
        expect(checkOpponents).toHaveBeenCalledTimes(1);
        expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
        await user.keyboard('{Enter}');
        expect(checkOpponents).toHaveBeenCalledTimes(2);
        expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
      });

      it('leaves focus alone if the player moved away during the check', async () => {
        const { finish } = await startCheck();
        const other = screen.getByRole('button', { name: 'Show board controls' });
        other.focus();
        await act(async () => finish(null));
        expect(other).toHaveFocus();
      });
    });

    describe('sandbox rematch check', () => {
      function playAgain(history?: 'missing', reply: 'service' | null = 'service') {
        finishGame(['human', 'ai'], 1, 1, 'ring_elimination', history);
        const result = screen.getByRole('dialog');
        const action = within(result).getByRole('button', { name: 'Play again' });
        let finish!: () => void;
        jest.mocked(checkOpponents).mockReturnValueOnce(
          new Promise<'service' | null>((resolve) => {
            finish = () => resolve(reply);
          })
        );
        action.focus();
        fireEvent.click(action);
        const signal = jest.mocked(checkOpponents).mock.calls.at(-1)?.[4];
        if (!signal) throw new Error('Missing rematch signal');
        return { result, signal, finish };
      }

      it.each(['pointer', 'space', 'enter'])(
        'does not restart a failed opponent check on a held %s',
        async (input) => {
          const user = userEvent.setup();
          const { result, finish } = playAgain(undefined, null);
          const modal = within(result);
          const stop = modal.getByRole('button', { name: 'Stop' });
          if (input === 'pointer') await user.pointer({ target: stop, keys: '[MouseLeft>]' });
          if (input === 'space') await user.keyboard('[Space>]');
          await act(async () => finish());
          const play = modal.getByRole('button', { name: 'Play again' });
          expect(play).toHaveFocus();
          if (input === 'pointer') await user.pointer({ target: play, keys: '[/MouseLeft]' });
          if (input === 'space') await user.keyboard('[/Space]');
          if (input === 'enter') {
            expect(fireEvent.keyDown(play, { key: 'Enter', repeat: true })).toBe(false);
          }
          expect(checkOpponents).toHaveBeenCalledTimes(1);
          expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
          jest.mocked(checkOpponents).mockResolvedValueOnce(null);
          await user.click(play);
          expect(checkOpponents).toHaveBeenCalledTimes(2);
        }
      );

      it('leaves focus on another result action when the opponent check fails', async () => {
        const { result, finish } = playAgain(undefined, null);
        const board = within(result).getByRole('button', { name: 'See the board' });
        board.focus();
        await act(async () => finish());
        expect(board).toHaveFocus();
        expect(within(result).getByRole('button', { name: 'Play again' })).toBeEnabled();
      });

      it('keeps progress and cancellation inside the result and lets the player retry', async () => {
        const { result, signal, finish } = playAgain();
        const modal = within(result);
        expect(modal.getByText('Checking the computer players…')).toHaveAttribute('role', 'status');
        const cancel = modal.getByRole('button', { name: 'Stop' });
        expect(screen.queryByText('Cancel check')).toBeNull();
        expect(screen.getAllByText('Checking the computer players…')).toHaveLength(1);
        expect(cancel).toHaveFocus();
        expect(modal.queryByRole('button', { name: 'Play again' })).toBeNull();
        fireEvent.click(cancel);
        expect(checkOpponents).toHaveBeenCalledTimes(1);
        expect(signal.aborted).toBe(true);
        const retry = modal.getByRole('button', { name: 'Play again' });
        expect(retry).toHaveFocus();
        expect(modal.queryByText('Checking the computer players…')).toBeNull();
        await act(async () => {
          finish();
        });
        expect(screen.getByRole('dialog')).toBe(result);
        expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
        sandboxValue.initLocalSandboxEngine.mockReturnValue({
          getGameState: () => createTestGameState({ currentPlayer: 1 }),
          configureOpponents: jest.fn(),
        });
        await act(async () => {
          fireEvent.click(retry);
        });
        expect(checkOpponents).toHaveBeenCalledTimes(2);
        expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
      });

      it('keeps review open if a rematch reply arrives after switching to review', async () => {
        const { signal, finish, result } = playAgain('missing');
        await act(async () => {
          fireEvent.click(within(result).getByRole('button', { name: 'Review game' }));
        });
        await act(async () => {
          finish();
        });
        expect(screen.getByText('Back to result')).toBeEnabled();
        expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
        expect(signal.aborted).toBe(true);
      });

      it.each(['Escape', 'See the board', 'Change the game'])(
        'does not start an abandoned rematch after %s',
        async (action) => {
          const { signal, finish, result } = playAgain();
          if (action === 'Escape') fireEvent.keyDown(document, { key: 'Escape' });
          else fireEvent.click(within(result).getByRole('button', { name: action }));
          if (action === 'Change the game')
            expect(sandboxValue.resetSandboxEngine).toHaveBeenCalled();
          else expect(screen.queryByRole('dialog')).toBeNull();
          await act(async () => {
            finish();
          });
          expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
          expect(signal.aborted).toBe(true);
        }
      );
    });

    describe('declining an optional step', () => {
      function renderCapturePhase(kinds: readonly ('ai' | 'human')[]) {
        const skip = { ...createTestMove(), type: 'skip_capture' as const, player: 1 };
        const engine = {
          getGameState: jest.fn(() =>
            createTestGameState({
              players: kinds.map((type, index) => createTestPlayer(index + 1, { type })),
              currentPlayer: 1,
              currentPhase: 'capture',
              maxPlayers: kinds.length,
            })
          ),
          getGameEndExplanation: () => null,
          getVictoryResult: () => null,
          getValidMoves: () => [skip],
          getLpsTrackingState: () => undefined,
          applyCanonicalMove: jest.fn().mockResolvedValue(undefined),
        };
        sandboxValue.sandboxEngine = engine;
        sandboxValue.isConfigured = true;
        mockedUseSandboxInteractions.mockReturnValue({
          ringToLeave: { shown: undefined, canChoose: false, now: () => ({}), next: () => {} },
          handleCellClick: jest.fn(),
          clearSelection: jest.fn(),
          recoveryChoices: [],
          maybeRunSandboxAiIfNeeded: jest.fn(),
        } as any);
        render(
          <MemoryRouter initialEntries={['/sandbox']}>
            <SandboxGameHost />
          </MemoryRouter>
        );
        return { engine, skip };
      }

      it('lets a desktop player stop instead of capturing', async () => {
        const { engine, skip } = renderCapturePhase(['human', 'ai']);

        fireEvent.click(screen.getByTestId('sandbox-skip-capture-button'));

        await waitFor(() => expect(engine.applyCanonicalMove).toHaveBeenCalledWith(skip));
      });

      it("never offers to skip on the computer's turn", () => {
        renderCapturePhase(['ai', 'human']);

        expect(screen.queryByTestId('optional-move-bar')).not.toBeInTheDocument();
      });
    });

    describe('advanced sidebar preference', () => {
      const key = 'ringrift_sandbox_sidebar_show_advanced';
      afterEach(() => localStorage.removeItem(key));

      it.each(['absent', 'stored', 'unavailable'])(
        'does not write the %s preference on setup',
        (mode) => {
          localStorage.removeItem(key);
          if (mode !== 'absent') localStorage.setItem(key, 'true');
          const original = Storage.prototype.getItem;
          let throwOnce = mode === 'unavailable';
          jest.spyOn(Storage.prototype, 'getItem').mockImplementation(function (this: Storage, k) {
            if (k === key && throwOnce) {
              throwOnce = false;
              throw new Error('temporarily unavailable');
            }
            return original.call(this, k);
          });
          const writes = jest.spyOn(Storage.prototype, 'setItem');
          render(
            <MemoryRouter initialEntries={['/sandbox']}>
              <SandboxGameHost />
            </MemoryRouter>
          );
          expect(throwOnce).toBe(false);
          expect(localStorage.getItem(key)).toBe(mode === 'absent' ? null : 'true');
          expect(writes.mock.calls.filter(([k]) => k === key)).toEqual([]);
        }
      );

      it('saves a manual change once and keeps it on return', () => {
        localStorage.removeItem(key);
        const writes = jest.spyOn(Storage.prototype, 'setItem');
        const view = finishGame(['human', 'human'], 1, 1);
        const details = () =>
          screen.getByTestId('sandbox-advanced-sidebar-panels') as HTMLDetailsElement;
        expect(details().open).toBe(false);
        details().open = true;
        fireEvent(details(), new Event('toggle'));
        view.unmount();
        view.remount();
        expect(details().open).toBe(true);
        fireEvent(details(), new Event('toggle'));
        expect(writes.mock.calls.filter(([k]) => k === key)).toEqual([[key, 'true']]);
      });
    });

    describe('pending replay fork', () => {
      function checkedSignal() {
        const signal = jest.mocked(checkOpponents).mock.calls.at(-1)?.[4];
        if (!signal) throw new Error('No opponent check signal');
        return signal;
      }

      function delayReadiness() {
        let resolve!: () => void;
        jest.mocked(checkOpponents).mockReturnValueOnce(
          new Promise<'service'>((done) => {
            resolve = () => done('service');
          })
        );
        return resolve;
      }

      function start(request: 'fork' | 'scenario' = 'fork') {
        const panel = jest.spyOn(sidebar, 'SandboxGameTools').mockReturnValue(null);
        const modal = jest.spyOn(picker, 'ScenarioPickerModal').mockReturnValue(null);
        const success = jest.spyOn(toast, 'success').mockReturnValue('fork');
        const position = createTestGameState({ id: 'recording', currentPlayer: 1 });
        const board = createTestGameState({ id: 'live', currentPlayer: 1 });
        sandboxValue.isConfigured = true;
        sandboxValue.sandboxEngine = {
          getGameState: () => board,
          getGameEndExplanation: () => null,
          getVictoryResult: () => null,
          getValidMoves: () => [],
          getLpsTrackingState: () => undefined,
        };
        const init = sandboxValue.initLocalSandboxEngine;
        init.mockReturnValue({
          getGameState: () => board,
          initFromSerializedState: jest.fn(),
          configureOpponents: jest.fn(),
          takeEmptySteps: jest.fn(),
        });
        const props = () => {
          const latest = panel.mock.calls.at(-1)?.[0];
          if (!latest) throw new Error('Missing sandbox sidebar');
          return latest;
        };
        render(
          <MemoryRouter initialEntries={['/sandbox']}>
            <SandboxGameHost />
          </MemoryRouter>
        );
        function selectScenario() {
          const pickerProps = modal.mock.calls.at(-1)?.[0];
          if (!pickerProps) throw new Error('Missing scenario picker');
          pickerProps.onSelectScenario({
            id: 'scenario',
            name: 'Practice',
            description: 'Synthetic',
            category: 'custom',
            tags: [],
            boardType: position.boardType,
            playerCount: 2,
            createdAt: '2026-01-01T00:00:00Z',
            source: 'custom',
            state: serializeGameState(position),
          });
        }
        const resolve = delayReadiness();
        if (request === 'scenario') {
          act(selectScenario);
        } else {
          act(() => {
            props().onReplayStateChange(position);
            props().onReplayModeChange(true);
          });
          act(() => {
            props().onForkFromReplay(position);
          });
        }
        const signal = checkedSignal();
        expect(signal.aborted).toBe(false);
        return { props, position, selectScenario, resolve, init, success, signal };
      }

      it.each(['fork', 'scenario'] as const)(
        'can cancel an active board launch for a %s',
        async (request) => {
          const { props, resolve, init, success, signal } = start(request);
          const currentGame = props().gameState;
          expect(currentGame?.id).toBe('live');
          expect(screen.getByText('Checking AI opponents…')).toHaveAttribute('role', 'status');
          fireEvent.click(screen.getByRole('button', { name: 'Cancel check' }));
          expect(signal.aborted).toBe(true);
          expect(screen.queryByText('Checking AI opponents…')).toBeNull();
          expect(screen.queryByText('Cancel check')).toBeNull();
          await act(async () => {
            resolve();
          });
          expect(props().gameState).toBe(currentGame);
          expect(props().isInReplayMode).toBe(request === 'fork');
          expect(init).not.toHaveBeenCalled();
          expect(success).not.toHaveBeenCalled();
        }
      );

      it.each(['exit', 'seek', 'replacement'])('ignores late readiness after %s', async (event) => {
        const { props, position, resolve, init, success, signal } = start();
        act(() => {
          if (event === 'exit') {
            props().onReplayStateChange(null);
            props().onReplayModeChange(false);
          } else {
            props().onReplayStateChange(
              event === 'seek' ? { ...position, currentPlayer: 2 } : { ...position, id: 'another' }
            );
          }
        });
        // Even a transport that ignores its abort must not replace the board.
        await act(async () => {
          resolve();
        });
        expect(init).not.toHaveBeenCalled();
        expect(success).not.toHaveBeenCalled();
        expect(signal.aborted).toBe(true);
        expect(props().isInReplayMode).toBe(event !== 'exit');
      });

      it('keeps the same position eligible until the check finishes', async () => {
        const { props, position, resolve, init, success, signal } = start();
        act(() => {
          props().onReplayStateChange(position);
        });
        await act(async () => {
          resolve();
        });
        expect(signal.aborted).toBe(false);
        expect(init).toHaveBeenCalledTimes(1);
        expect(success).toHaveBeenCalledWith('Forked from move 0');
        expect(props().isInReplayMode).toBe(false);
      });

      it('keeps the replacement fork cancellable when the first reply arrives late', async () => {
        const { props, position, resolve, init } = start();
        const next = { ...position, currentPlayer: 2 };
        act(() => {
          props().onReplayStateChange(next);
        });
        const finish = delayReadiness();
        act(() => {
          props().onForkFromReplay(next);
        });
        expect(checkOpponents).toHaveBeenCalledTimes(2);
        const signal = checkedSignal();
        await act(async () => {
          resolve();
        });
        expect(signal.aborted).toBe(false);
        act(() => {
          props().onReplayModeChange(false);
        });
        expect(signal.aborted).toBe(true);
        await act(async () => {
          finish();
        });
        expect(init).not.toHaveBeenCalled();
      });

      it('releases the launch for a scenario even while the old check is stuck', async () => {
        const { props, resolve, init, selectScenario } = start();
        act(() => {
          props().onReplayStateChange(null);
          props().onReplayModeChange(false);
        });
        await act(async () => {
          selectScenario();
        });
        expect(checkOpponents).toHaveBeenCalledTimes(2);
        expect(init).toHaveBeenCalledTimes(1);
        await act(async () => {
          resolve();
        });
        expect(init).toHaveBeenCalledTimes(1);
      });
    });

    describe('match timing', () => {
      const original = window.__RINGRIFT_SANDBOX_AI_META__;
      beforeEach(() => {
        jest.spyOn(sounds, 'useGameSoundEffects').mockImplementation(() => {});
        jest.spyOn(announcements, 'useGameStateAnnouncements').mockImplementation(() => {});
        window.__RINGRIFT_SANDBOX_AI_META__ = {};
      });
      afterEach(() => {
        if (original) window.__RINGRIFT_SANDBOX_AI_META__ = original;
        else delete window.__RINGRIFT_SANDBOX_AI_META__;
      });

      function timedBoard(strict = false, completed = false) {
        const players = [
          createTestPlayer(1, { type: 'human' }),
          createTestPlayer(2, { type: 'ai' }),
        ];
        let state = createTestGameState({
          players,
          currentPlayer: 1,
          gameStatus: completed ? 'completed' : 'active',
        });
        let done = completed;
        const result = {
          winner: 2,
          reason: 'ring_elimination',
          finalScore: { territorySpaces: {}, ringsEliminated: { 2: 18 }, ringsRemaining: {} },
        };
        const engine = {
          getGameState: () => state,
          getGameEndExplanation: () => null,
          getVictoryResult: () => (done ? result : null),
          getValidMoves: () => [],
          getLpsTrackingState: () => undefined,
        };
        sandboxValue.sandboxEngine = engine;
        sandboxValue.isConfigured = true;
        const Wrapper = strict ? React.StrictMode : React.Fragment;
        const host = () => (
          <Wrapper>
            <MemoryRouter>
              <SandboxGameHost />
            </MemoryRouter>
          </Wrapper>
        );
        let view = render(host());
        const refresh = () => {
          sandboxValue.sandboxStateVersion++;
          view.rerender(host());
        };
        return {
          refresh,
          reply(ms: number, timestamp: number, gameId = state.id) {
            recordSandboxAiDiagnostics({
              gameId,
              timestamp,
              thinkingTimeMs: ms,
              playerNumber: 2,
              numPlayers: 2,
              requestedDifficulty: 5,
              boardType: 'square8',
              source: 'service',
            });
            const moveNumber = state.history.length + 1;
            const action = { ...createTestMove(2, { moveNumber }), type: 'place_ring' as const };
            const progress = { markers: 0, collapsed: 0, eliminated: 0, S: 0 };
            state = {
              ...state,
              history: [
                ...state.history,
                {
                  moveNumber,
                  action,
                  actor: 2,
                  phaseBefore: 'ring_placement',
                  phaseAfter: 'movement',
                  statusBefore: 'active',
                  statusAfter: 'active',
                  progressBefore: progress,
                  progressAfter: progress,
                },
              ],
              moveHistory: [...state.moveHistory, action],
            };
            refresh();
          },
          returnToBoard(awayMs = 0) {
            view.unmount();
            if (awayMs) jest.setSystemTime(Date.now() + awayMs);
            view = render(host());
          },
          replace(id: string) {
            state = createTestGameState({ players, id, currentPlayer: 1 });
            sandboxValue.sandboxEngine = { ...engine };
            refresh();
          },
          finish() {
            done = true;
            state = { ...state, gameStatus: 'completed' };
            refresh();
            skipToResult();
          },
        };
      }

      it.each(['switch', 'sign out and switch', 'return to board', 'setup', 'same account'])(
        'limits an unconfirmed game to its creator after %s',
        async (change) => {
          // Use the real launch handler. The sandbox provider outlives this page.
          sandboxValue.setBackendSandboxError.mockImplementation((issue: unknown) => {
            sandboxValue.backendSandboxError = issue;
          });
          jest.mocked(gameApi.createGame).mockRejectedValueOnce(new UnconfirmedGameCreation());
          const setup = () => (
            <MemoryRouter initialEntries={['/sandbox']}>
              <SandboxGameHost />
            </MemoryRouter>
          );
          const page = render(setup());
          await act(async () => {
            fireEvent.click(screen.getByRole('button', { name: /^(Start game|Launch game)$/i }));
          });
          expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
          const auth = mockedUseAuth();
          if (!auth.user) throw new Error('Missing test viewer');
          const other = { ...auth, user: { ...auth.user, id: 'user-2' } };
          if (change === 'setup') {
            mockedUseAuth.mockReturnValue(other);
            page.rerender(setup());
            expect(screen.queryByText(UNCONFIRMED_ONLINE_GAME)).toBeNull();
          } else {
            page.unmount();
            const board = timedBoard();
            const engine = sandboxValue.sandboxEngine;
            const check = () => screen.queryByRole('link', { name: 'Check games in a new tab' });
            expect(check()).toBeVisible();
            if (change === 'sign out and switch') {
              mockedUseAuth.mockReturnValue({ ...auth, user: null });
              board.refresh();
              expect(check()).toBeNull();
            }
            const renew = change === 'same account';
            mockedUseAuth.mockReturnValue(renew ? { ...auth, user: { ...auth.user } } : other);
            if (change === 'return to board') board.returnToBoard();
            else board.refresh();
            if (renew) expect(check()).toBeVisible();
            else {
              expect(check()).toBeNull();
              expect(screen.queryByText(UNCONFIRMED_ONLINE_GAME)).toBeNull();
            }
            expect(sandboxValue.sandboxEngine).toBe(engine);
          }
          expect(gameApi.createGame).toHaveBeenCalledTimes(1);
          expect(sandboxValue.initLocalSandboxEngine).toHaveBeenCalledTimes(1);
        }
      );

      it('hides the online clock link on sign-out', () => {
        sandboxValue.backendSandboxError = { unconfirmedFor: 'user-1' };
        mockedUseAuth.mockReturnValue({ ...mockedUseAuth(), user: null });
        timedBoard();
        expect(screen.queryByRole('link', { name: 'Check games in a new tab' })).toBeNull();
      });

      it('keeps a way to check the online clock from local practice', () => {
        sandboxValue.sandboxStallWarning = 'Still waiting for the local opponent';
        sandboxValue.backendSandboxError = { unconfirmedFor: 'user-1' };
        timedBoard();
        const link = screen.getByRole('link', { name: 'Check games in a new tab' });
        expect(link).toHaveAttribute('href', '/lobby');
        expect(link).toHaveAttribute('target', '_blank');
        expect(link).toHaveAttribute('rel', 'noopener noreferrer');
        fireEvent.click(screen.getByRole('button', { name: 'Dismiss online game notice' }));
        expect(sandboxValue.setBackendSandboxError).toHaveBeenCalledWith(null);
        expect(screen.getByText('Still waiting for the local opponent')).toBeVisible();
        expect(sandboxValue.setSandboxStallWarning).not.toHaveBeenCalled();
        expect(gameApi.createGame).not.toHaveBeenCalled();
      });

      describe('wall-clock duration', () => {
        beforeEach(() => {
          jest.useFakeTimers({ now: 1_000_000 });
        });
        afterEach(() => {
          jest.useRealTimers();
        });
        const duration = () => screen.queryByText('Length')?.nextElementSibling?.textContent;
        it.each([false, true])(
          'retains the active start across navigation (strict %s)',
          (strict) => {
            const board = timedBoard(strict);
            jest.setSystemTime(Date.now() + 60_000);
            board.returnToBoard(30_000);
            board.finish();
            expect(duration()).toBe('1 min 30 s');
          }
        );
        it('retains the finish on later visits without counting time after victory', () => {
          const board = timedBoard();
          jest.setSystemTime(Date.now() + 80_000);
          board.finish();
          expect(duration()).toBe('1 min 20 s');
          board.returnToBoard(900_000);
          expect(duration()).toBe('1 min 20 s');
          board.returnToBoard(5_000);
          expect(duration()).toBe('1 min 20 s');
        });
        it.each(['new-id', 'test-game-123'])(
          'starts a new duration for a replacement engine with ID %s',
          (id) => {
            const board = timedBoard();
            jest.setSystemTime(Date.now() + 60_000);
            board.replace(id);
            jest.setSystemTime(Date.now() + 2_000);
            board.finish();
            expect(duration()).toBe('2 s');
          }
        );
        it('omits the duration when a board was already finished on first visit', () => {
          timedBoard(false, true);
          expect(screen.queryByText('Length')).toBeNull();
        });
        it('never shows negative elapsed time after a system clock adjustment', () => {
          const board = timedBoard();
          jest.setSystemTime(Date.now() - 15_000);
          board.finish();
          expect(duration()).toBe('0 s');
        });
      });

      const displayedAverage = () =>
        screen.queryByText('Computer’s average think')?.nextElementSibling?.textContent;
      it.each(['plain', 'strict', 'reopen midgame', 'reopen after victory'])(
        'averages all three replies (%s)',
        (mode) => {
          const board = timedBoard(mode === 'strict');
          board.reply(100, 1);
          board.reply(200, 2);
          if (mode === 'reopen midgame') board.returnToBoard();
          board.reply(600, 3);
          board.finish();
          if (mode === 'reopen after victory') board.returnToBoard();
          expect(displayedAverage()).toBe('0.3 s');
        }
      );
      it.each(['new-game', 'test-game-123'])(
        'starts fresh on a replacement engine with id %s',
        (id) => {
          const board = timedBoard();
          board.reply(100, 1);
          board.replace(id);
          board.reply(600, 2);
          board.finish();
          expect(displayedAverage()).toBe('0.6 s');
        }
      );
      it('ignores invalid samples, other games and repeated observations', () => {
        const board = timedBoard();
        board.reply(100, 1);
        board.reply(100, 1);
        board.reply(NaN, 2);
        board.reply(700, 3, 'another-game');
        board.reply(500, 4);
        board.finish();
        expect(displayedAverage()).toBe('0.3 s');
      });
    });

    describe('replay sharing', () => {
      // The offer sits in a section that starts closed.
      const share = () => screen.queryByText('Save the replay');
      const submit = () => fireEvent.click(screen.getByText('Save the replay'));
      function win(history: 'retained' | 'missing' = 'retained') {
        return finishGame(['human', 'ai'], 1, 1, 'ring_elimination', history);
      }
      function pendingShare() {
        let resolve!: (response: StoreGameResponse) => void;
        const pending = new Promise<StoreGameResponse>((done) => {
          resolve = done;
        });
        const service = getReplayService();
        jest.spyOn(service, 'isConfigured').mockReturnValue(true);
        const store = jest.spyOn(service, 'storeGame').mockReturnValue(pending);
        const success = jest.spyOn(toast, 'success').mockReturnValue('saved');
        return {
          store,
          success,
          complete: (response: StoreGameResponse) =>
            act(async () => {
              resolve(response);
              await pending;
            }),
        };
      }
      it('explains a missing opening instead of offering an impossible share', () => {
        const { store } = pendingShare();
        win('missing');
        expect(share()).toBeNull();
        expect(
          screen.getByText(/Sharing requires a recording from the starting position/i)
        ).toBeInTheDocument();
        expect(store).not.toHaveBeenCalled();
      });
      it('does not share a different board’s opening', () => {
        const { store } = pendingShare();
        opening.current = createTestGameState({ id: 'other-board' });
        win('missing');
        expect(share()).toBeNull();
        expect(screen.getByText(/starting position/i)).toBeInTheDocument();
        expect(store).not.toHaveBeenCalled();
      });
      it('keeps sharing unavailable when the service is disabled', () => {
        const { store } = pendingShare();
        jest.mocked(getReplayService().isConfigured).mockReturnValue(false);
        win();
        expect(share()).toBeNull();
        expect(screen.getByText(/replay service is unavailable/i)).toBeInTheDocument();
        expect(store).not.toHaveBeenCalled();
      });
      it.each([
        [1, ['human', 'ai', 'human']],
        [3, ['human', 'ai', 'human']],
        [4, ['ai', 'human', 'human', 'human']],
        [4, ['human', 'ai', 'ai', 'human']],
      ] as const)('offers replay sharing to the human winner in seat %i', async (winner, seats) => {
        const { store, complete } = pendingShare();
        finishGame(seats, 1, winner, 'ring_elimination', 'retained');
        fireEvent.click(screen.getByText('More about this game'));
        expect(store).not.toHaveBeenCalled();
        expect(screen.getByRole('button', { name: 'Save the replay' })).toBeVisible();
        submit();
        await complete({ success: true });
        expect(store).toHaveBeenCalledTimes(1);
        expect(store.mock.calls[0][0].metadata).toMatchObject({
          submissionIntent: 'replay_review',
          humanWon: true,
          humanPlayerNumber: winner,
          winnerPlayerNumber: winner,
          numPlayers: seats.length,
          playerTypes: seats,
        });
      });

      it.each([
        ['computer win', ['human', 'human', 'ai'], 3],
        ['human-only game', ['human', 'human', 'human'], 3],
        ['draw', ['human', 'ai', 'human'], undefined],
      ] as const)('offers no replay share for a %s', (_, seats, winner) => {
        const { store } = pendingShare();
        finishGame(seats, 1, winner, undefined, 'retained');
        expect(share()).toBeNull();
        expect(store).not.toHaveBeenCalled();
      });

      it('offers no share for a loss even when an opening is available', () => {
        const { store } = pendingShare();
        finishGame(['human', 'ai'], 1, 2, 'ring_elimination', 'retained');
        expect(share()).toBeNull();
        expect(screen.queryByText(/replay/i)).toBeNull();
        expect(store).not.toHaveBeenCalled();
      });
      it('offers no share for a win with trial rules', () => {
        const { store } = pendingShare();
        const rules = rulesForNewGame('square8', 2, { edges: 'sides' });
        finishGame(['human', 'ai'], 1, 1, 'ring_elimination', 'retained', rules);
        expect(share()).toBeNull();
        expect(store).not.toHaveBeenCalled();
      });
      it.each([
        ['minimax', 'mcts', 'mixed'],
        ['mcts', 'minimax', 'mixed'],
        ['mcts', 'mcts', 'mcts'],
      ])(
        'describes both computer opponents (%s and %s) without attributing the first model to both',
        async (first, second, expected) => {
          const { store, complete } = pendingShare();
          finishGame(['human', 'ai', 'ai'], 1, 1, 'ring_elimination', 'retained');
          const game = opening.current;
          if (!game) throw new Error('Missing opening');
          const previous = window.__RINGRIFT_SANDBOX_AI_META__;
          window.__RINGRIFT_SANDBOX_AI_META__ = {};
          try {
            [first, second].forEach((aiType, i) =>
              recordSandboxAiDiagnostics({
                timestamp: 1,
                gameId: game.id,
                boardType: game.boardType,
                numPlayers: 3,
                playerNumber: i + 2,
                requestedDifficulty: 5,
                source: 'service',
                aiType,
                nnModelId: 'model-' + i,
              })
            );
            fireEvent.click(screen.getByText('More about this game'));
            expect(store).not.toHaveBeenCalled();
            submit();
            await complete({ success: true });
            expect(store).toHaveBeenCalledTimes(1);
            const metadata = store.mock.calls[0][0].metadata;
            expect(metadata).toMatchObject({
              playerTypes: ['human', 'ai', 'ai'],
              opponent_type: expected,
              engine_mode: expected,
              opponent_model_id: null,
            });
            expect(metadata?.aiDiagnostics).toBeUndefined();
          } finally {
            if (previous) window.__RINGRIFT_SANDBOX_AI_META__ = previous;
            else delete window.__RINGRIFT_SANDBOX_AI_META__;
          }
        }
      );

      it('returns to a pending replay save without submitting a second copy', async () => {
        const { store, complete } = pendingShare();
        win();
        submit();
        fireEvent.click(screen.getByText('See the board'));
        fireEvent.click(screen.getByRole('button', { name: 'See the result' }));
        expect(screen.getByText('Saving…')).toBeInTheDocument();
        await complete({ success: true });
        expect(screen.getByText(/^Replay saved/)).toBeInTheDocument();
        expect(store).toHaveBeenCalledTimes(1);
        expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
      });

      it('leaves a failed save available for a deliberate retry after viewing the board', async () => {
        const { store, complete } = pendingShare();
        win();
        submit();
        fireEvent.click(screen.getByText('See the board'));
        await complete({ success: false, message: 'Please retry' });
        fireEvent.click(screen.getByRole('button', { name: 'See the result' }));
        expect(screen.getByRole('button', { name: 'Try again', hidden: true })).toBeEnabled();
        expect(store).toHaveBeenCalledTimes(1);
        expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
      });

      it('retains the saved receipt after a version update', async () => {
        const { store, complete } = pendingShare();
        const view = win();
        expect(store).not.toHaveBeenCalled();
        submit();
        await complete({ success: true });
        expect(screen.getByText(/^Replay saved\./)).toBeInTheDocument();
        sandboxValue.sandboxStateVersion++;
        view.refresh();
        expect(share()).toBeNull();
        expect(screen.getByText(/^Replay saved\./)).toBeInTheDocument();
        expect(store).toHaveBeenCalledTimes(1);
      });
      it('follows a pending share across navigation and keeps its receipt on return', async () => {
        const { store, complete } = pendingShare();
        const view = win();
        submit();
        view.unmount();
        const back = view.remount();
        expect(share()).toBeNull();
        expect(screen.getByText('Saving…')).toBeInTheDocument();
        await complete({ success: true });
        expect(screen.getByText(/^Replay saved\./)).toBeInTheDocument();
        back.unmount();
        view.remount();
        expect(screen.getByText(/^Replay saved\./)).toBeInTheDocument();
        expect(store).toHaveBeenCalledTimes(1);
      });
      it.each([true, false])(
        'isolates a late response (success=%s) from a new game with the same ID',
        async (ok) => {
          const { success, complete } = pendingShare();
          const view = win();
          submit();
          sandboxValue.sandboxEngine = { ...sandboxValue.sandboxEngine };
          sandboxValue.sandboxStateVersion++;
          view.refresh();
          expect(share()).toBeEnabled();
          await complete({ success: ok, message: 'Previous game error' });
          expect(screen.queryByText('Replay saved')).toBeNull();
          expect(screen.queryByText('Previous game error')).toBeNull();
          expect(success).not.toHaveBeenCalled();
          expect(share()).toBeEnabled();
        }
      );
      it('allows an explicit retry for the same game after failure', async () => {
        const { store, complete } = pendingShare();
        win();
        submit();
        await complete({ success: false, message: 'Please retry' });
        store.mockResolvedValue({ success: true });
        await act(async () => {
          fireEvent.click(screen.getByRole('button', { name: 'Try again', hidden: true }));
        });
        expect(screen.getByText(/^Replay saved\./)).toBeInTheDocument();
        expect(store).toHaveBeenCalledTimes(2);
      });
    });

    describe('recording disclosure', () => {
      it('warns about possible recording sync before quick start and untimed launch', () => {
        render(
          <MemoryRouter>
            <SandboxGameHost />
          </MemoryRouter>
        );
        const notice = () =>
          screen.queryByText(
            /with auto-save on, recordings of local games may sync to the server/i
          );
        expect(notice()).toBeVisible();
        expect(screen.getByText(/we try to save this game to your account/i)).toBeVisible();
        fireEvent.click(screen.getByRole('checkbox', { name: 'Use a clock' }));
        expect(notice()).toBeVisible();
        expect(screen.getByText(/untimed games run on a local board/i)).toBeVisible();
        expect(
          screen.queryByText(/not saved to your account|backend first/i)
        ).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Start game' })).toBeEnabled();
        expect(gameApi.createGame).not.toHaveBeenCalled();
      });

      it('keeps a signed-out player on device saves in either clock mode', () => {
        mockedUseAuth.mockReturnValue({ ...mockedUseAuth(), user: null });
        render(
          <MemoryRouter>
            <SandboxGameHost />
          </MemoryRouter>
        );
        expect(
          screen.getByText(/Guest games with auto-save enabled are stored on this device/i)
        ).toBeVisible();
        fireEvent.click(screen.getByRole('checkbox', { name: 'Use a clock' }));
        expect(
          screen.getByText(/Guest games with auto-save enabled are stored on this device/i)
        ).toBeVisible();
        expect(screen.queryByText(/may sync to the server/i)).not.toBeInTheDocument();
        expect(screen.getByRole('button', { name: 'Start game' })).toBeEnabled();
      });
    });

    it.each([false, true])('keeps the chosen clock on a retained engine (enabled %s)', (timed) => {
      jest.useFakeTimers();
      try {
        const host = () => (
          <MemoryRouter initialEntries={['/sandbox']}>
            <SandboxGameHost />
          </MemoryRouter>
        );
        const first = render(host());
        const toggle = screen.getByRole('checkbox', { name: 'Use a clock' });
        expect(toggle).toBeChecked();
        if (!timed) fireEvent.click(toggle);
        const active = createTestGameState({
          currentPlayer: 1,
          players: [createTestPlayer(1, { type: 'human' }), createTestPlayer(2, { type: 'ai' })],
        });
        const forfeitOnTime = jest.fn(() => false);
        sandboxValue.sandboxEngine = {
          getGameState: () => active,
          getGameEndExplanation: () => null,
          getVictoryResult: () => null,
          getValidMoves: () => [],
          getLpsTrackingState: () => undefined,
          forfeitOnTime,
        };
        sandboxValue.isConfigured = true;
        first.rerender(host());
        const clock = () => screen.queryByTestId('player-clock-1');
        expect(Boolean(clock())).toBe(timed);
        first.unmount();
        const returned = render(host());
        jest.setSystemTime(Date.now() + 16 * 60 * 1000);
        act(() => jest.advanceTimersByTime(1000));
        expect(forfeitOnTime.mock.calls).toEqual(timed ? [[1]] : []);
        expect(Boolean(clock())).toBe(timed);
        returned.unmount();
      } finally {
        jest.useRealTimers();
      }
    });

    describe('sandbox session record', () => {
      const key = 'ringrift_sandbox_session_record';
      const record = () => JSON.parse(sessionStorage.getItem(key) ?? 'null');

      it.each([
        ['all AI', ['ai', 'ai'], 1],
        ['shared keyboard', ['human', 'human'], 2],
      ] as const)('excludes %s results before the next solo game', (_label, kinds, winner) => {
        sessionStorage.setItem(key, JSON.stringify({ wins: 2, losses: 1 }));
        const observed = finishGame(kinds, 1, winner);
        expect(record()).toEqual({ wins: 2, losses: 1 });
        expect(screen.queryByText('Your games so far')).not.toBeInTheDocument();
        observed.unmount();

        finishGame(['ai', 'human'], 2, 2);
        expect(record()).toEqual({ wins: 3, losses: 1 });
        expect(screen.getByText('3 won, 1 lost')).toBeInTheDocument();
      });

      it.each([
        ['reload', 1, 0],
        ['navigate', 3, 1],
      ] as const)('keeps new scores on route changes after %s', (type, wins, losses) => {
        const original = Object.getOwnPropertyDescriptor(performance, 'getEntriesByType');
        Object.defineProperty(performance, 'getEntriesByType', {
          configurable: true,
          value: (kind: string) => (kind === 'navigation' ? [{ type }] : []),
        });
        try {
          sessionStorage.setItem(key, JSON.stringify({ wins: 2, losses: 1 }));
          const first = finishGame(['human', 'ai'], 1, 1);
          expect(record()).toEqual({ wins, losses });
          first.unmount();

          finishGame(['human', 'ai'], 1, 2);
          expect(record()).toEqual({ wins, losses: losses + 1 });
          expect(screen.getByText(`${wins} won, ${losses + 1} lost`)).toBeInTheDocument();
        } finally {
          if (original) Object.defineProperty(performance, 'getEntriesByType', original);
          else Reflect.deleteProperty(performance, 'getEntriesByType');
        }
      });

      it('starts fresh if the session record is unreadable', () => {
        sessionStorage.setItem(key, '{');
        finishGame(['ai', 'human'], 2, 2);
        expect(record()).toEqual({ wins: 1, losses: 0 });
      });

      it.each([
        [1, 1, 0],
        [2, 0, 1],
      ])('counts the result for seat %i only once across route changes', (winner, wins, losses) => {
        const completed = mockedUseFirstTimePlayer().markGameCompleted;
        const first = finishGame(['human', 'ai'], 1, winner);
        expect(record()).toEqual({ wins, losses });
        first.unmount();
        const returned = first.remount();
        expect(record()).toEqual({ wins, losses });
        expect(screen.getByText(`${wins} won, ${losses} lost`)).toBeInTheDocument();
        expect(completed).toHaveBeenCalledTimes(1);
        returned.unmount();

        // Each fresh engine gets its own result even with the same fixture ID.
        finishGame(['human', 'ai'], 1, winner);
        expect(record()).toEqual({ wins: wins * 2, losses: losses * 2 });
        expect(completed).toHaveBeenCalledTimes(2);
      });

      it('emits only one scenario completion for the retained engine', () => {
        const useActual = scenarios.useSandboxScenarios;
        const scenario = { id: 'fixture', name: 'Example', source: 'curated' };
        jest.spyOn(scenarios, 'useSandboxScenarios').mockImplementation((args) => ({
          ...useActual(args),
          lastLoadedScenario: scenario,
        }));
        const log = jest
          .spyOn(telemetry, 'logSandboxScenarioCompleted')
          .mockResolvedValue(undefined);
        const first = finishGame(['human', 'ai'], 1, 1);
        expect(log).toHaveBeenCalledTimes(1);
        first.unmount();
        first.remount();
        expect(log).toHaveBeenCalledTimes(1);
      });

      it('counts solo losses in a later seat and ignores draws', () => {
        const lost = finishGame(['ai', 'ai', 'human'], 1, 1);
        expect(record()).toEqual({ wins: 0, losses: 1 });
        lost.unmount();
        finishGame(['human', 'ai'], 1);
        expect(record()).toEqual({ wins: 0, losses: 1 });
        expect(screen.getByText('0 won, 1 lost')).toBeInTheDocument();
      });
    });

    it.each([
      ['second seat wins', ['ai', 'human'], 2, 2, 2],
      ['first seat wins', ['human', 'ai'], 1, 1, 1],
      ['AI wins', ['ai', 'human'], 1, 1, 2],
      ['all AI', ['ai', 'ai'], 1, 1, undefined],
      ['hot seat', ['human', 'human'], 1, 1, undefined],
      ['third seat wins', ['ai', 'ai', 'human'], 3, 3, 3],
    ] as const)(
      'routes turn and victory feedback for %s',
      (_label, kinds, currentPlayer, winner, seat) => {
        const { sound, announce, turnSeat, isYourTurn } = finishGame(kinds, currentPlayer, winner);
        expect({
          turnSeat,
          isYourTurn,
          isWinner: announce.mock.calls.at(-1)?.[0].isWinner,
          endSeat: sound.mock.calls.at(-1)?.[0].myPlayerNumber,
        }).toEqual({
          turnSeat: seat,
          isYourTurn: currentPlayer === seat,
          isWinner: winner === seat,
          endSeat: seat,
        });
      }
    );
  });

  it('renders sandbox setup view when not configured', () => {
    render(
      <MemoryRouter initialEntries={['/sandbox']}>
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(screen.getByRole('radio', { name: /You and the computer/ })).toBeChecked();
    expect(screen.getByRole('radio', { name: /Small square/ })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Start the guided game' })).toBeEnabled();
  });

  it('leaves the player on setup when they decline a downgrade', async () => {
    jest.mocked(checkOpponents).mockResolvedValueOnce(null);
    render(
      <MemoryRouter initialEntries={['/sandbox']}>
        <SandboxGameHost />
      </MemoryRouter>
    );
    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));
    await waitFor(() =>
      expect(checkOpponents).toHaveBeenCalledWith(
        'square8',
        2,
        [5],
        false,
        expect.any(AbortSignal),
        'setup'
      )
    );
    expect(gameApi.createGame).not.toHaveBeenCalled();
    expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
  });

  it('does not launch two boards from repeated clicks during readiness', async () => {
    let finish!: (mode: 'service') => void;
    const result = new Promise<'service'>((resolve) => {
      finish = resolve;
    });
    jest.mocked(checkOpponents).mockReturnValue(result);
    (gameApi.createGame as jest.Mock).mockResolvedValue({ id: 'one-game' });
    render(
      <MemoryRouter initialEntries={['/sandbox']}>
        <SandboxGameHost />
      </MemoryRouter>
    );
    const start = screen.getByRole('button', { name: 'Start game' });
    fireEvent.click(start);
    fireEvent.click(start);
    await act(async () => {
      finish('service');
      await result;
    });
    expect(checkOpponents).toHaveBeenCalledTimes(1);
    expect(gameApi.createGame).toHaveBeenCalledTimes(1);
  });

  it('ignores a live readiness answer after leaving the setup page', async () => {
    let finish!: (mode: 'service') => void;
    const result = new Promise<'service'>((resolve) => {
      finish = resolve;
    });
    jest.mocked(checkOpponents).mockReturnValueOnce(result);
    (gameApi.createGame as jest.Mock).mockResolvedValue({ id: 'stale' });
    const host = render(
      <MemoryRouter initialEntries={['/sandbox']}>
        <SandboxGameHost />
      </MemoryRouter>
    );
    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));
    host.unmount();
    await act(async () => {
      finish('service');
      await result;
    });
    expect(gameApi.createGame).not.toHaveBeenCalled();
    expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
  });

  describe('setup opponent check focus', () => {
    function begin() {
      let decline!: () => void;
      jest.mocked(checkOpponents).mockReturnValueOnce(
        new Promise<null>((resolve) => {
          decline = () => resolve(null);
        })
      );
      render(
        <MemoryRouter initialEntries={['/sandbox']}>
          <button type="button">Leave setup</button>
          <SandboxGameHost />
        </MemoryRouter>
      );
      const start = screen.getByRole('button', {
        name: 'Start game',
      });
      start.focus();
      fireEvent.click(start);
      const cancel = screen.getByRole('button', { name: 'Cancel check' });
      return { start, cancel, decline };
    }

    it('hands keyboard focus to Cancel check and returns it to the enabled start button', async () => {
      const { start, cancel, decline } = begin();
      expect(start).toBeDisabled();
      expect(cancel).toHaveFocus();
      expect(fireEvent.keyDown(cancel, { key: 'Enter', repeat: true })).toBe(false);
      fireEvent.click(cancel);
      expect(start).toBeEnabled();
      expect(start).toHaveFocus();
      expect(fireEvent.keyDown(start, { key: 'Enter', repeat: true })).toBe(false);
      await act(async () => {
        decline();
      });
      expect(start).toHaveFocus();
    });

    it('returns to the selected service game when the player declines an alternative', async () => {
      const { start, cancel, decline } = begin();
      cancel.focus();
      await act(async () => {
        decline();
      });
      expect(start).toBeEnabled();
      expect(start).toHaveFocus();
      expect(sandboxValue.initLocalSandboxEngine).not.toHaveBeenCalled();
    });

    it('does not retry when Space pressed on Cancel check is released after the check ends', async () => {
      const user = userEvent.setup();
      const { start, decline } = begin();
      await user.keyboard('[Space>]');
      await act(async () => {
        decline();
      });
      expect(start).toHaveFocus();
      await user.keyboard('[/Space]');
      expect(checkOpponents).toHaveBeenCalledTimes(1);
      jest.mocked(checkOpponents).mockResolvedValueOnce(null);
      await user.keyboard('[Space]');
      expect(checkOpponents).toHaveBeenCalledTimes(2);
    });

    it('leaves focus outside setup when the player has moved on', async () => {
      const { decline } = begin();
      const outside = screen.getByRole('button', { name: 'Leave setup' });
      outside.focus();
      await act(async () => {
        decline();
      });
      expect(outside).toHaveFocus();
    });
  });

  it('lets the player cancel a pending check and start again before it returns', async () => {
    let finish!: (mode: 'service') => void;
    const late = new Promise<'service'>((resolve) => {
      finish = resolve;
    });
    jest.mocked(checkOpponents).mockReturnValueOnce(late).mockResolvedValueOnce('service');
    (gameApi.createGame as jest.Mock).mockResolvedValue({ id: 'confirmed' });
    render(
      <MemoryRouter initialEntries={['/sandbox']}>
        <SandboxGameHost />
      </MemoryRouter>
    );
    const start = screen.getByRole('button', { name: 'Start game' });
    fireEvent.click(start);
    expect(start).toBeDisabled();
    fireEvent.click(screen.getByRole('button', { name: 'Cancel check' }));
    expect(start).toBeEnabled();
    fireEvent.click(start);
    await waitFor(() => expect(gameApi.createGame).toHaveBeenCalledTimes(1));
    await act(async () => {
      finish('service');
      await late;
    });
    expect(gameApi.createGame).toHaveBeenCalledTimes(1);
  });

  it('attempts to create backend game when Launch Game is clicked', async () => {
    const createGameMock = gameApi.createGame as jest.Mock;
    createGameMock.mockResolvedValue({ id: 'game-123' } as any);

    render(
      <MemoryRouter initialEntries={['/sandbox']}>
        <SandboxGameHost />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));

    await waitFor(() => {
      expect(createGameMock).toHaveBeenCalledTimes(1);
    });

    expect(createGameMock).toHaveBeenCalledWith(
      expect.objectContaining({
        boardType: 'square8',
        maxPlayers: 2,
        isRated: false,
        isPrivate: true,
        aiOpponents: { count: 1, difficulty: [5], mode: 'service' },
      }),
      'user-1'
    );
  });

  it('falls back to local sandbox engine when backend game creation fails', async () => {
    const createGameMock = gameApi.createGame as jest.Mock;
    createGameMock.mockRejectedValue(new Error('backend failure'));

    const initLocalSandboxEngine = sandboxValue.initLocalSandboxEngine as jest.Mock;
    const setBackendSandboxError = sandboxValue.setBackendSandboxError as jest.Mock;

    const { unmount } = render(
      <MemoryRouter initialEntries={['/sandbox']}>
        <Toaster />
        <SandboxGameHost />
      </MemoryRouter>
    );

    // Click Launch Game to trigger backend attempt + fallback.
    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));

    await waitFor(() => {
      expect(createGameMock).toHaveBeenCalledTimes(1);
    });

    // Backend failure should trigger a local sandbox engine initialisation.
    expect(initLocalSandboxEngine).toHaveBeenCalledTimes(1);
    expect(initLocalSandboxEngine).toHaveBeenCalledWith(
      expect.objectContaining({
        boardType: 'square8',
        numPlayers: 2,
      })
    );

    // The setup screen unmounts on a local start. The global notice must survive.
    const message =
      'Started local practice. Check your games in the lobby. An online game may also have started with its clock running.';
    expect(screen.getByText(message)).toBeInTheDocument();
    expect(setBackendSandboxError).toHaveBeenCalledWith(message);
    unmount();
    toast.remove('sandbox-local-fallback');
  });

  it('skips backend game creation and starts a local sandbox when unauthenticated', async () => {
    const createGameMock = gameApi.createGame as jest.Mock;
    createGameMock.mockResolvedValue({ id: 'game-should-not-be-used' } as any);

    const initLocalSandboxEngine = sandboxValue.initLocalSandboxEngine as jest.Mock;

    mockedUseAuth.mockReturnValue({
      user: null,
      isLoading: false,
      login: jest.fn(),
      register: jest.fn(),
      logout: jest.fn(),
      updateUser: jest.fn(),
    } as any);

    render(
      <MemoryRouter initialEntries={['/sandbox']}>
        <Toaster />
        <SandboxGameHost />
      </MemoryRouter>
    );

    expect(screen.getByRole('button', { name: 'Start game' })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Start game' }));

    await waitFor(() => {
      expect(initLocalSandboxEngine).toHaveBeenCalledTimes(1);
    });

    expect(screen.queryByText(/Started local practice/)).not.toBeInTheDocument();
    expect(createGameMock).not.toHaveBeenCalled();
  });

  // The setup handler spread the change and then put the old seat list back,
  // so "All people" and "All computers" did nothing (found in the browser).
  it.each([
    ['All computers', 'ai'],
    ['All people', 'human'],
  ])('"%s" sets every active seat', (label, type) => {
    sandboxValue.config = {
      ...sandboxValue.config,
      numPlayers: 3,
      playerTypes: ['human', 'ai', 'human', 'ai'],
    };
    render(
      <MemoryRouter initialEntries={['/sandbox']}>
        <SandboxGameHost />
      </MemoryRouter>
    );

    fireEvent.click(screen.getByRole('button', { name: 'More options' }));
    fireEvent.click(screen.getByRole('button', { name: label }));

    const setConfig = sandboxValue.setConfig as jest.Mock;
    const update = setConfig.mock.calls.at(-1)?.[0];
    const next = typeof update === 'function' ? update(sandboxValue.config) : update;
    expect(next.playerTypes.slice(0, 3)).toEqual([type, type, type]);
    expect(next.playerTypes[3]).toBe('ai');
  });
});
