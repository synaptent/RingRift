import { act, renderHook } from '@testing-library/react';
import { useSandboxScenarios } from '../../../src/client/hooks/useSandboxScenarios';
import { ClientSandboxEngine } from '../../../src/client/sandbox/ClientSandboxEngine';
import { loadCustomScenarios } from '../../../src/client/sandbox/scenarioLoader';
import type { LoadableScenario } from '../../../src/client/sandbox/scenarioTypes';
import { saveCurrentGameState } from '../../../src/client/sandbox/statePersistence';
import { adaptHistoryToGameRecord } from '../../../src/client/services/ReplayService';
import { replayMetadata } from '../../../src/server/services/replayMetadata';
import { reconstructStateAtMove } from '../../../src/shared/engine/replayHelpers';

jest.mock('react-hot-toast', () => ({ toast: { success: jest.fn(), error: jest.fn() } }));

describe('forking a recorded placement', () => {
  afterEach(() => localStorage.clear());

  it.each([
    ['square8', 0, { x: 2, y: 2 }, { x: 2, y: 3 }],
    ['hex8', 12345, { x: 0, y: 0, z: 0 }, { x: 1, y: 0, z: -1 }],
  ] as const)(
    'keeps the %s board and seed %i after saving and reopening',
    (boardType, seed, from, to) => {
      const timestamp = '2026-01-01T00:00:00Z';
      const actor = { playerId: 'p1', playerName: 'P1', timestamp };
      const gameId = 'recorded';
      const { rngSeed } = replayMetadata({ status: 'completed', rngSeed: seed });
      const { record } = adaptHistoryToGameRecord(
        {
          gameId,
          ...(rngSeed !== undefined && { rngSeed }),
          totalMoves: 4,
          moves: [
            {
              ...actor,
              moveNumber: 1,
              moveType: 'place_ring',
              moveData: { player: 1, to: from, placementCount: 1 },
            },
            { ...actor, moveNumber: 2, moveType: 'move_stack', moveData: { player: 1, from, to } },
            { ...actor, moveNumber: 3, moveType: 'no_line_action', moveData: { player: 1 } },
            { ...actor, moveNumber: 4, moveType: 'no_territory_action', moveData: { player: 1 } },
          ],
          result: { reason: 'timeout', winner: 1 },
        },
        {
          id: gameId,
          status: 'completed',
          boardType,
          maxPlayers: 2,
          isRated: false,
          allowSpectators: true,
          players: [
            { id: 'p1', username: 'P1', rating: 1200 },
            { id: 'p2', username: 'P2', rating: 1200 },
          ],
          winner: { id: 'p1', username: 'P1' },
          createdAt: timestamp,
          updatedAt: timestamp,
          startedAt: timestamp,
          endedAt: timestamp,
          moveCount: 4,
        }
      );
      expect(reconstructStateAtMove(record, 4)).toMatchObject({
        gameStatus: 'completed',
        currentPlayer: 2,
        winner: 1,
      });
      // Fork between the placement and the move, before the timeout.
      const position = reconstructStateAtMove(record, 1);
      expect(position.rngSeed).toBe(seed);
      expect(position.board.stacks.size).toBe(1);
      expect(position.moveHistory).toHaveLength(1);
      const interactionHandler = { requestChoice: jest.fn() };
      const restore = ({ state }: LoadableScenario) => {
        const engine = new ClientSandboxEngine({
          config: { boardType, numPlayers: 2, playerKinds: ['human', 'human'] },
          interactionHandler,
        });
        engine.initFromSerializedState(state, ['human', 'human'], interactionHandler);
        return engine;
      };
      const init = jest.fn(restore);
      const { result } = renderHook(() => useSandboxScenarios({ initSandboxWithScenario: init }));
      act(() => {
        result.current.handleForkFromReplay(position, 1);
      });
      expect(init).toHaveBeenCalledTimes(1);
      expect(init.mock.calls[0][0].state.rngSeed).toBe(seed);
      const start = init.mock.results[0];
      if (start.type !== 'return') throw new Error('Fork did not start');
      const fork = start.value.getGameState();
      expect(fork.id).not.toBe(position.id);
      const saved = saveCurrentGameState(fork, { name: 'Replay fork' });
      const loaded = loadCustomScenarios().find((row) => row.id === saved.id);
      if (!loaded) throw new Error('Missing saved fork');
      const resumed = restore(loaded).getGameState();
      expect(resumed.rngSeed).toBe(seed);
      expect(resumed.board.stacks).toEqual(position.board.stacks);
      expect(resumed.currentPhase).toBe(position.currentPhase);
      expect(resumed.currentPlayer).toBe(position.currentPlayer);
      expect(resumed.moveHistory).toHaveLength(1);
    }
  );
});
