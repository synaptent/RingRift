/**
 * Pins the answers of the sandbox parity CLI, which reaches into private
 * members of ClientSandboxEngine.
 */
import { mkdtempSync, rmSync, writeFileSync } from 'fs';
import { tmpdir } from 'os';
import { join } from 'path';

import { createInitialGameState } from '../../../src/shared/engine/initialState';
import type { GameState, Move, Position, RingStack } from '../../../src/shared/types/game';
import { positionToString } from '../../../src/shared/types/game';

const CLI = '../../../src/client/sandbox/test-sandbox-parity-cli';
const at = (x: number, y: number): Position => ({ x, y });

function stack(position: Position, rings: number[]): RingStack {
  const controllingPlayer = rings[0];
  const other = rings.findIndex((ring) => ring !== controllingPlayer);
  return {
    position,
    rings,
    stackHeight: rings.length,
    capHeight: other === -1 ? rings.length : other,
    controllingPlayer,
  };
}

function gameWith(stacks: RingStack[] = []): GameState {
  const state = createInitialGameState(
    'parity-cli',
    'square8',
    [1, 2].map((playerNumber) => ({
      id: `p${playerNumber}`,
      username: `p${playerNumber}`,
      type: 'human' as const,
      playerNumber,
      isReady: true,
      timeRemaining: 600,
      ringsInHand: 18,
      eliminatedRings: 0,
      territorySpaces: 0,
    })),
    { type: 'blitz', initialTime: 600, increment: 0 }
  );
  stacks.forEach((s) => state.board.stacks.set(positionToString(s.position), s));
  return state;
}

describe('sandbox parity CLI', () => {
  const argv = process.argv;
  let dir: string;
  let log: jest.SpyInstance;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'parity-cli-'));
    log = jest.spyOn(console, 'log').mockImplementation(() => undefined);
  });

  afterEach(() => {
    process.argv = argv;
    log.mockRestore();
    rmSync(dir, { recursive: true, force: true });
  });

  function ask(state: GameState, move: Partial<Move>): unknown {
    const maps = (key: 'stacks' | 'markers' | 'collapsedSpaces' | 'territories') =>
      Object.fromEntries(state.board[key]);
    const gameState = {
      ...state,
      board: {
        ...state.board,
        stacks: maps('stacks'),
        markers: maps('markers'),
        collapsedSpaces: maps('collapsedSpaces'),
        territories: maps('territories'),
      },
    };
    const file = join(dir, 'input.json');
    writeFileSync(file, JSON.stringify({ gameState, move: { player: 1, ...move } }));
    process.argv = ['node', 'cli', file];
    jest.isolateModules(() => {
      require(CLI);
    });
    expect(log).toHaveBeenCalledTimes(1);
    return JSON.parse(log.mock.calls[0][0]);
  }

  const answer = (isValid: boolean) => ({ status: 'success', isValid, stateHash: '' });
  const ready = () => gameWith([stack(at(0, 0), [1, 1]), stack(at(0, 2), [2])]);
  const withLine = () => {
    const state = gameWith();
    const positions = [at(0, 0), at(1, 0), at(2, 0), at(3, 0)];
    state.board.formedLines = [{ positions, player: 1, length: 4, direction: at(1, 0) }];
    return state;
  };

  it.each<[string, () => GameState, Partial<Move>, boolean]>([
    ['a ring on an empty space', gameWith, { type: 'place_ring', to: at(3, 3) }, true],
    ['a ring outside the board', gameWith, { type: 'place_ring', to: at(9, 9) }, false],
    ['a legal step', ready, { type: 'move_stack', from: at(0, 0), to: at(2, 0) }, true],
    [
      'a step that is too short',
      ready,
      { type: 'move_stack', from: at(0, 0), to: at(1, 0) },
      false,
    ],
    [
      'a legal jump',
      ready,
      { type: 'overtaking_capture', from: at(0, 0), captureTarget: at(0, 2), to: at(0, 3) },
      true,
    ],
    [
      'a jump over nothing',
      ready,
      { type: 'overtaking_capture', from: at(0, 0), captureTarget: at(2, 0), to: at(3, 0) },
      false,
    ],
    ['a space in an own line', withLine, { type: 'process_line', to: at(2, 0) }, true],
    ['a space beside the line', withLine, { type: 'process_line', to: at(2, 1) }, false],
    ['land outside its phase', gameWith, { type: 'choose_territory_option', to: at(0, 0) }, false],
    ['a forced elimination', gameWith, { type: 'forced_elimination', to: at(0, 0) }, true],
  ])('%s', (_name, state, move, isValid) => {
    expect(ask(state(), move)).toEqual(answer(isValid));
  });
});
