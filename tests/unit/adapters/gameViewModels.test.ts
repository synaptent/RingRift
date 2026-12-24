import { toHUDViewModel } from '../../../src/client/adapters/gameViewModels';
import { GameState, Player, BoardState, PlayerChoice } from '../../../src/shared/types/game';
import { GameEndExplanation } from '../../../src/shared/engine/gameEndExplanation';
import { getWeirdStateBanner } from '../../../src/client/utils/gameStateWeirdness';

jest.mock('../../../src/client/utils/gameStateWeirdness', () => {
  const actual = jest.requireActual('../../../src/client/utils/gameStateWeirdness');
  return {
    ...actual,
    getWeirdStateBanner: jest.fn(actual.getWeirdStateBanner),
  };
});

// Helper to create minimal game state
function createTestGameState(players: Player[]): GameState {
  const board: BoardState = {
    stacks: new Map(),
    markers: new Map(),
    collapsedSpaces: new Map(),
    territories: new Map(),
    formedLines: [],
    eliminatedRings: { 1: 0, 2: 0 },
    size: 8,
    type: 'square8',
  };

  return {
    id: 'test-game',
    boardType: 'square8',
    board,
    players,
    currentPhase: 'ring_placement',
    currentPlayer: 1,
    moveHistory: [],
    history: [],
    timeControl: { type: 'rapid', initialTime: 600, increment: 0 },
    spectators: [],
    gameStatus: 'active',
    createdAt: new Date(),
    lastMoveAt: new Date(),
    isRated: false,
    maxPlayers: players.length,
    totalRingsInPlay: 36,
    totalRingsEliminated: 0,
    victoryThreshold: 18, // RR-CANON-R061: ringsPerPlayer
    territoryVictoryThreshold: 33,
  };
}

function createPlayers(): Player[] {
  return [
    {
      id: 'p1',
      username: 'Alice',
      playerNumber: 1,
      type: 'human',
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
    {
      id: 'p2',
      username: 'Bob',
      playerNumber: 2,
      type: 'human',
      isReady: true,
      timeRemaining: 0,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    },
  ];
}

describe('gameViewModels', () => {
  afterEach(() => {
    (getWeirdStateBanner as jest.Mock).mockClear();
  });

  describe('toHUDViewModel - gameEndExplanation weirdState derivation', () => {
    it('derives structural-stalemate weirdState from explanation', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);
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

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        gameEndExplanation: explanation,
      });

      expect(vm.weirdState).toBeDefined();
      expect(vm.weirdState?.type).toBe('structural-stalemate');
      expect(vm.weirdState?.tone).toBe('critical');
      // The full tiebreak order (RR-CANON-R173).
      expect(vm.weirdState?.body).toMatch(
        /territory.*rings out.*in hand count.*markers.*last completed a turn action/i
      );
    });

    it('derives last-player-standing weirdState from LPS explanation', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);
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

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        gameEndExplanation: explanation,
      });

      expect(vm.weirdState).toBeDefined();
      expect(vm.weirdState?.type).toBe('last-player-standing');
      expect(vm.weirdState?.tone).toBe('warning');
      expect(vm.weirdState?.title).toContain('Last Player Standing');
      expect(vm.weirdState?.body).toContain(
        'For 3 full rounds in a row, only one player could place, move or capture'
      );

      // When nobody else has a ring left, the engine ends the game at once.
      // The rules ask for three rounds (a known engine difference).
      gameState.players = gameState.players.map((p) =>
        p.playerNumber === 1 ? p : { ...p, ringsInHand: 0 }
      );
      const early = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        gameEndExplanation: explanation,
      });
      expect(early.weirdState?.body).toMatch(/^Nobody else has any rings left/);
    });

    it('prefers explanation-based weirdState over legacy detection', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);
      // Legacy detection would normally return nothing for this clean state

      const explanation: GameEndExplanation = {
        outcomeType: 'structural_stalemate',
        victoryReasonCode: 'victory_structural_stalemate_tiebreak',
        primaryConceptId: 'structural_stalemate',
        uxCopy: {
          shortSummaryKey: 'game_end.structural_stalemate.short',
          detailedSummaryKey: 'game_end.structural_stalemate.detailed',
        },
        boardType: 'square8',
        numPlayers: 2,
        winnerPlayerId: 'p1',
      };

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        gameEndExplanation: explanation,
      });

      expect(vm.weirdState).toBeDefined();
      expect(vm.weirdState?.type).toBe('structural-stalemate');
    });

    it('falls back to legacy detection when explanation key is unrecognized', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);
      const explanation: GameEndExplanation = {
        outcomeType: 'ring_elimination',
        victoryReasonCode: 'victory_ring_majority',
        primaryConceptId: 'ring_majority',
        uxCopy: {
          shortSummaryKey: 'game_end.ring_elimination.short',
          detailedSummaryKey: 'game_end.ring_elimination.detailed',
        },
        boardType: 'square8',
        numPlayers: 2,
        winnerPlayerId: 'p1',
      };

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        gameEndExplanation: explanation,
      });

      // Should be undefined as ring elimination is not a weird state
      expect(vm.weirdState).toBeUndefined();
    });

    it('falls back to legacy detection when explanation is null', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        gameEndExplanation: null,
      });

      expect(vm.weirdState).toBeUndefined();
    });

    it('handles empty uxCopy gracefully', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);
      const explanation: GameEndExplanation = {
        outcomeType: 'structural_stalemate',
        victoryReasonCode: 'victory_structural_stalemate_tiebreak',
        primaryConceptId: 'structural_stalemate',
        uxCopy: {
          shortSummaryKey: '',
          detailedSummaryKey: '',
        },
        boardType: 'square8',
        numPlayers: 2,
        winnerPlayerId: 'p1',
      };

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        gameEndExplanation: explanation,
      });

      expect(vm.weirdState).toBeDefined();
      expect(vm.weirdState?.type).toBe('structural-stalemate');
    });
  });

  describe('toHUDViewModel - weird-state banners and decision phases', () => {
    it('surfaces ANM/forced-elimination banner copy from legacy weird-state detection', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);
      gameState.currentPlayer = 1;

      (getWeirdStateBanner as jest.Mock).mockReturnValue({
        type: 'active-no-moves-movement',
        playerNumber: 1,
      });

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        gameEndExplanation: null,
      });

      expect(vm.weirdState).toBeDefined();
      expect(vm.weirdState?.type).toBe('active-no-moves-movement');
      expect(vm.weirdState?.tone).toBe('warning');
      // Avoid brittle exact copy matches; assert on the key semantic:
      // a blocked player chooses one stack and gives up its whole cap.
      expect(vm.weirdState?.body).toMatch(/no(where to go|moves available)/i);
      expect(vm.weirdState?.body).toMatch(/must choose one of their stacks/i);
    });

    it('sets decisionPhase.canSkip for territory region_order choices that include a skip option', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);
      gameState.currentPhase = 'territory_processing';
      gameState.board.territories = new Map([
        [
          'r1',
          {
            spaces: [{ x: 0, y: 0 }],
            controllingPlayer: 1,
            isDisconnected: true,
          },
        ],
      ]);

      const pendingChoice: PlayerChoice = {
        id: 'choice-region-order',
        gameId: gameState.id,
        type: 'region_order',
        playerNumber: 1,
        prompt: 'Choose territory region',
        options: [
          {
            regionId: 'r1',
            size: 3,
            moveId: 'm-keep',
            representativePosition: { x: 0, y: 0 },
          },
          {
            regionId: 'skip',
            size: 0,
            moveId: 'm-skip',
            representativePosition: { x: 99, y: 99 },
          },
        ],
      };

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        pendingChoice,
      });

      expect(vm.decisionPhase).toBeDefined();
      expect(vm.decisionPhase?.shortLabel).toBe('Area');
      expect(vm.decisionPhase?.canSkip).toBe(true);
    });
  });

  describe('toHUDViewModel - lpsTracking passthrough (RR-CANON-R172)', () => {
    it('passes lpsTracking to HUD view model when provided', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);
      const lpsTracking = {
        roundIndex: 5,
        consecutiveExclusiveRounds: 2,
        consecutiveExclusivePlayer: 1,
      };

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
        lpsTracking,
      });

      expect(vm.lpsTracking).toBeDefined();
      expect(vm.lpsTracking).toEqual({
        roundIndex: 5,
        consecutiveExclusiveRounds: 2,
        consecutiveExclusivePlayer: 1,
      });
    });

    it('does not include lpsTracking when not provided', () => {
      const players = createPlayers();
      const gameState = createTestGameState(players);

      const vm = toHUDViewModel(gameState, {
        connectionStatus: 'connected',
        lastHeartbeatAt: null,
        isSpectator: false,
      });

      expect(vm.lpsTracking).toBeUndefined();
    });
  });
});
