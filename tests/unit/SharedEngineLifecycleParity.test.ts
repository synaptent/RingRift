import { GameEngine } from '../../src/shared/engine/GameEngine';
import { createInitialGameState } from '../../src/shared/engine/initialState';
import {
  getValidMoveTypesForPhase,
  isMoveValidInPhase,
} from '../../src/shared/engine/phaseValidation';
import {
  reconstructStateAtMove,
  replaySandboxActions,
} from '../../src/shared/engine/replayHelpers';
import type { GameState as EngineGameState } from '../../src/shared/engine/types';
import type { GamePhase, GameState, Player, TimeControl } from '../../src/shared/types/game';
import type { GameRecord } from '../../src/shared/types/gameRecord';

const DEFAULT_TIME_CONTROL: TimeControl = {
  type: 'classical',
  initialTime: 600,
  increment: 5,
};

function makePlayers(count: number): Player[] {
  return Array.from({ length: count }, (_, idx) => ({
    id: `p${idx + 1}`,
    username: `Player ${idx + 1}`,
    type: 'ai',
    playerNumber: idx + 1,
    isReady: true,
    timeRemaining: 600_000,
    ringsInHand: 18,
    eliminatedRings: 0,
    territorySpaces: 0,
  }));
}

function makeActiveState(
  boardType: 'square8' | 'hex8' = 'square8',
  numPlayers: number = 2,
  rulesOptions?: GameState['rulesOptions']
): GameState {
  const base = createInitialGameState(
    'lifecycle-parity-test',
    boardType,
    makePlayers(numPlayers),
    DEFAULT_TIME_CONTROL,
    false,
    42,
    rulesOptions
  );
  return { ...base, gameStatus: 'active' };
}

describe('Shared engine lifecycle parity regressions (Wave 31)', () => {
  describe('phaseValidation prototype and unknown phase guards', () => {
    it('rejects unknown and prototype-key phases without throwing TypeError', () => {
      expect(isMoveValidInPhase('place_ring', 'toString' as unknown as GamePhase)).toBe(false);
      expect(isMoveValidInPhase('resign', 'toString' as unknown as GamePhase)).toBe(false);
      expect(isMoveValidInPhase('resign', 'nonexistent_phase' as unknown as GamePhase)).toBe(false);
      expect(() => getValidMoveTypesForPhase('toString' as unknown as GamePhase)).not.toThrow();
      expect(getValidMoveTypesForPhase('toString' as unknown as GamePhase)).toEqual([]);
      // Existing pinned contract: game_over still allows meta moves
      expect(isMoveValidInPhase('resign', 'game_over')).toBe(true);
      expect(getValidMoveTypesForPhase('game_over')).toEqual(['resign', 'timeout']);
    });
  });

  describe('GameEngine rules parity and lifecycle guards', () => {
    it('ignores opponent-only formed lines instead of deadlocking the acting player in line_processing', () => {
      const state = makeActiveState('square8', 2);
      state.currentPhase = 'movement';
      state.currentPlayer = 1;
      // Opponent (P2) already has a 4-marker line along row 5; P1 has no line.
      for (let x = 0; x < 4; x += 1) {
        state.board.markers.set(`${x},5`, {
          player: 2,
          position: { x, y: 5 },
          type: 'regular',
        });
      }
      state.board.stacks.set('0,0', {
        position: { x: 0, y: 0 },
        rings: [1],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 1,
      });

      const engine = new GameEngine(state as unknown as EngineGameState);
      const event = engine.processAction({
        type: 'MOVE_STACK',
        playerId: 1,
        from: { x: 0, y: 0 },
        to: { x: 0, y: 1 },
      });

      expect(event.type).toBe('ACTION_PROCESSED');
      const next = engine.getGameState();
      expect(next.currentPhase).toBe('ring_placement');
      expect(next.currentPlayer).toBe(2);
    });

    it('normalizes 2D and 3D hex coordinates for mustMoveFromStackKey on hex8', () => {
      const state = makeActiveState('hex8', 2);
      state.currentPhase = 'ring_placement';
      state.currentPlayer = 1;

      const engine = new GameEngine(state as unknown as EngineGameState);
      const placeEvent = engine.processAction({
        type: 'PLACE_RING',
        playerId: 1,
        position: { x: 0, y: 0, z: 0 },
        count: 1,
      });
      expect(placeEvent.type).toBe('ACTION_PROCESSED');

      // Follow up with 2D hex coordinates (z omitted) for the same origin cell (0,0,0)
      const moveEvent = engine.processAction({
        type: 'MOVE_STACK',
        playerId: 1,
        from: { x: 0, y: 0 },
        to: { x: 1, y: 0, z: -1 },
      });
      expect(moveEvent.type).toBe('ACTION_PROCESSED');
    });

    it('rejects actions when gameStatus is already terminal (completed/abandoned/finished)', () => {
      for (const status of ['completed', 'finished', 'abandoned'] as const) {
        const state = makeActiveState('square8', 2);
        state.gameStatus = status;
        state.currentPhase = 'ring_placement';
        state.currentPlayer = 1;

        const engine = new GameEngine(state as unknown as EngineGameState);
        const event = engine.processAction({
          type: 'PLACE_RING',
          playerId: 1,
          position: { x: 3, y: 3 },
          count: 1,
        });

        expect(event.type).toBe('ERROR_OCCURRED');
        if (event.type === 'ERROR_OCCURRED') {
          expect(event.payload.code).toBe('GAME_NOT_ACTIVE');
        }
      }
    });

    it('enforces the continuing stack position during chain_capture', () => {
      const state = makeActiveState('square8', 2);
      state.currentPhase = 'movement';
      state.currentPlayer = 1;

      // Attacker stack A at (0,0) captures target at (0,1) -> lands (0,2), then can capture (0,3) -> (0,4).
      state.board.stacks.set('0,0', {
        position: { x: 0, y: 0 },
        rings: [1, 1],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 1,
      });
      state.board.stacks.set('0,1', {
        position: { x: 0, y: 1 },
        rings: [2],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 2,
      });
      state.board.stacks.set('0,3', {
        position: { x: 0, y: 3 },
        rings: [2],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 2,
      });

      // Unrelated P1 stack B at (5,0) that also has a capture available at (5,1) -> (5,2).
      state.board.stacks.set('5,0', {
        position: { x: 5, y: 0 },
        rings: [1, 1],
        stackHeight: 2,
        capHeight: 2,
        controllingPlayer: 1,
      });
      state.board.stacks.set('5,1', {
        position: { x: 5, y: 1 },
        rings: [2],
        stackHeight: 1,
        capHeight: 1,
        controllingPlayer: 2,
      });

      const engine = new GameEngine(state as unknown as EngineGameState);
      const firstCapture = engine.processAction({
        type: 'OVERTAKING_CAPTURE',
        playerId: 1,
        from: { x: 0, y: 0 },
        captureTarget: { x: 0, y: 1 },
        to: { x: 0, y: 2 },
      });
      expect(firstCapture.type).toBe('ACTION_PROCESSED');
      expect(engine.getGameState().currentPhase).toBe('chain_capture');

      // Attempting to continue the chain from unrelated stack B at (5,0) must fail
      const wrongStackContinue = engine.processAction({
        type: 'CONTINUE_CHAIN',
        playerId: 1,
        from: { x: 5, y: 0 },
        captureTarget: { x: 5, y: 1 },
        to: { x: 5, y: 2 },
      });
      expect(wrongStackContinue.type).toBe('ERROR_OCCURRED');
    });
  });

  describe('replayHelpers structural validation', () => {
    it('rejects invalid numPlayers in replaySandboxActions and non-array moves/players in reconstructStateAtMove', () => {
      const opening = makeActiveState('square8', 2);
      opening.players = opening.players.slice(0, 1);

      expect(() =>
        replaySandboxActions(
          {
            id: opening.id,
            numPlayers: 1,
            winner: undefined,
            outcome: 'abandonment',
            moves: [],
            totalMoves: 0,
            finalScore: {
              ringsEliminated: {},
              territorySpaces: {},
              ringsRemaining: {},
            },
          },
          opening,
          () => {}
        )
      ).toThrow('Invalid replay opening.');

      const badRecord = {
        id: 'bad-record',
        boardType: 'square8',
        numPlayers: 2,
        isRated: false,
        players: null,
        outcome: 'draw',
        finalScore: { ringsEliminated: {}, territorySpaces: {}, ringsRemaining: {} },
        startedAt: '2026-01-01T00:00:00Z',
        endedAt: '2026-01-01T00:00:00Z',
        totalMoves: 0,
        totalDurationMs: 0,
        moves: null,
        metadata: {
          recordVersion: '1.0',
          createdAt: '2026-01-01T00:00:00Z',
          source: 'self_play',
          tags: [],
        },
      } as unknown as GameRecord;

      expect(() => reconstructStateAtMove(badRecord, 0)).toThrow(
        'GameRecord must include players and moves arrays.'
      );
    });
  });
});
