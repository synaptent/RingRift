/**
 * Hosted (online) games: a human's recovery move goes through the server
 * GameEngine (RR-CANON-R110-R115). Companion to
 * ClientSandboxEngine.recoveryMoves.test.ts, where the sandbox used to refuse
 * recovery moves outright. Same position: the overlength recovery contract
 * vector (square8, 3 players) plus a second player-2 stack holding one of
 * player 1's rings, so Option 1 can be paid from either stack.
 */
import * as fs from 'fs';
import * as path from 'path';
import { GameEngine } from '../../src/server/game/GameEngine';
import { deserializeGameState } from '../../src/shared/engine/contracts/serialization';
import type { Move, Player, TimeControl } from '../../src/shared/types/game';

const timeControl: TimeControl = { initialTime: 600, increment: 0, type: 'blitz' };

function players(): Player[] {
  return [1, 2, 3].map((n) => ({
    id: `p${n}`,
    username: `Player${n}`,
    type: 'human',
    playerNumber: n,
    isReady: true,
    timeRemaining: timeControl.initialTime * 1000,
    ringsInHand: n === 1 ? 0 : 5,
    eliminatedRings: 0,
    territorySpaces: 0,
  })) as Player[];
}

function engineAtRecoveryPosition(): GameEngine {
  const file = path.join(__dirname, '../fixtures/contract-vectors/v2/recovery_action.vectors.json');
  const bundle = JSON.parse(fs.readFileSync(file, 'utf8'));
  const vector = (bundle.vectors ?? bundle).find(
    (v: { id: string }) => v.id === 'recovery.overlength_option1'
  );
  const raw = JSON.parse(JSON.stringify(vector.input.state));
  raw.board.stacks['6,5'] = { ...raw.board.stacks['4,4'], position: { x: 6, y: 5 } };
  const loaded = deserializeGameState(raw);

  const engine = new GameEngine('hosted-recovery', 'square8', players(), timeControl, false);
  engine.startGame();
  const engineAny = engine as unknown as { gameState: Record<string, unknown> };
  const live = engineAny.gameState as Record<string, any>;
  live.board = loaded.board;
  live.currentPlayer = 1;
  live.currentPhase = 'movement';
  live.moveHistory = [];
  live.history = [];
  return engine;
}

describe('hosted game: human recovery move', () => {
  it('offers one recovery move per paying stack and applies the one chosen', async () => {
    const engine = engineAtRecoveryPosition();
    const recovery = engine
      .getValidMoves(1)
      .filter((m: Move) => m.type === 'recovery_slide' && m.recoveryOption === 1);
    expect(recovery.map((m) => (m.extractionStacks ?? []).join()).sort()).toEqual(['4,4', '6,5']);

    const chosen = recovery.find((m) => (m.extractionStacks ?? []).includes('6,5')) as Move;
    const { id: _id, timestamp: _ts, moveNumber: _n, ...submitted } = chosen;
    const result = await engine.makeMove(submitted as Move);

    expect(result.success).toBe(true);
    const after = engine.getGameState();
    expect(after.board.stacks.get('6,5')?.stackHeight).toBe(2);
    expect(after.board.stacks.get('4,4')?.stackHeight).toBe(3);
    expect(after.players.find((p) => p.playerNumber === 1)?.territorySpaces).toBe(4);
  });
});
