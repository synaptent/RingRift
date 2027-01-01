/**
 * The TypeScript half of ai-service/scripts/compare_allowed_moves.py, which starts it.
 *
 * Reads one JSON line per position from stdin: the moves that the Python engine allows there and
 * the move that was played. Replays the played moves, asks this engine for its own list at every
 * position and prints the differences as one JSON report.
 */
import { createInterface } from 'node:readline';
import type { BoardType, Move } from '../src/shared/types/game';
import { getValidMoves } from '../src/shared/engine/orchestration/turnOrchestrator';
import { moveMatchKey } from '../src/shared/engine/serviceMove';
import { shouldOfferSwapSides } from '../src/shared/engine/swapSidesHelpers';
import { CanonicalReplayEngine } from '../src/shared/replay/CanonicalReplayEngine';

interface GameLine {
  game: string;
  board: BoardType;
  players: number;
  turnProtocol?: 'explicit-v2';
}
interface PositionLine {
  hash: string;
  allowed: Move[];
  played?: Move;
  /** Why Python doesn't accept the played move */
  refused?: string;
}
interface Difference {
  game: string;
  step: number;
  phase: string;
  player: number;
  pieces: number;
  problem: string;
  onlyPython?: string[];
  onlyTypeScript?: string[];
}

/**
 * Everything a player chooses. The shared key leaves out the rings that an elimination costs, so
 * add them. Python doesn't state them for a forced elimination, where the stack settles the cost.
 */
function choice(move: Move): string {
  const paid = move.type === 'eliminate_rings_from_stack';
  // The shared key also accepts old names of a move. Both engines use today's names, so compare them.
  const cost = paid ? JSON.stringify([move.eliminatedRings ?? null, move.eliminationContext]) : '';
  return `${move.type} ${moveMatchKey(move)}${cost}`;
}

/** The entry to record in the two phases where this engine returns an empty list for no choice. */
const NOTHING_TO_CHOOSE: Partial<Record<string, Move['type']>> = {
  line_processing: 'no_line_action',
  territory_processing: 'no_territory_action',
};

/** The entries of a that b lacks. An entry that a list holds twice counts twice. */
function missingFrom(b: string[], a: string[]): string[] {
  const left = new Map<string, number>();
  for (const key of b) left.set(key, (left.get(key) ?? 0) + 1);
  return a.filter((key) => {
    const count = left.get(key) ?? 0;
    left.set(key, count - 1);
    return count <= 0;
  });
}

async function main(): Promise<void> {
  const report = {
    games: 0,
    positions: 0,
    moves: 0,
    byPhase: {} as Record<string, number>,
    byMove: {} as Record<string, number>,
    /** Recordings that hold a move that today's rules don't allow, compared up to that move */
    stopped: [] as string[],
    differences: [] as Difference[],
  };
  let engine: CanonicalReplayEngine | null = null;
  let game = '';
  let step = 0;

  for await (const line of createInterface({ input: process.stdin })) {
    const data = JSON.parse(line) as GameLine | PositionLine;
    if ('game' in data) {
      const options = {
        strictReplay: true,
        gameId: data.game,
        boardType: data.board,
        numPlayers: data.players,
      };
      engine = new CanonicalReplayEngine(options);
      if (data.turnProtocol) {
        // Use the same fresh replay state as verify-recorded-playback.ts.
        engine = new CanonicalReplayEngine({
          ...options,
          initialState: { ...engine.getState(), rulesOptions: { turnProtocol: data.turnProtocol } },
        });
      }
      game = data.game;
      step = 0;
      report.games += 1;
      continue;
    }
    if (!engine) continue; // The rest of a game that stopped

    const state = engine.getState();
    const note = (problem: string, lists: Partial<Difference> = {}) =>
      report.differences.push({
        game,
        step,
        phase: state.currentPhase,
        player: state.currentPlayer,
        pieces: state.board.stacks.size + state.board.markers.size,
        problem,
        ...lists,
      });

    if (engine.getStateHash() !== data.hash) {
      note('The engines are not in the same position');
      engine = null;
      continue;
    }
    if (state.gameStatus === 'active') {
      const own = getValidMoves(state);
      if (shouldOfferSwapSides(state)) {
        own.push({ type: 'swap_sides', player: 2 } as Move);
      }
      // Python's caller sends the entry to record when a phase offers no choice. Name it here too.
      const nothing = NOTHING_TO_CHOOSE[state.currentPhase];
      if (own.length === 0 && nothing) {
        own.push({ type: nothing, player: state.currentPlayer } as Move);
      }
      const python = data.allowed.map(choice);
      const typescript = own.map(choice);
      const onlyPython = missingFrom(typescript, python);
      const onlyTypeScript = missingFrom(python, typescript);
      report.positions += 1;
      report.moves += data.allowed.length;
      report.byPhase[state.currentPhase] = (report.byPhase[state.currentPhase] ?? 0) + 1;
      for (const { type } of data.allowed) report.byMove[type] = (report.byMove[type] ?? 0) + 1;
      if (onlyPython.length || onlyTypeScript.length) {
        note('The lists differ', { onlyPython, onlyTypeScript });
      }
    }
    if (data.played) {
      const result = await engine.applyMove({
        ...data.played,
        to: data.played.to ?? { x: 0, y: 0 },
        id: String(step + 1),
        timestamp: new Date(0),
        thinkTime: 0,
      });
      if (result.success !== !data.refused) {
        note(
          result.success
            ? `Only Python refuses the played move: ${data.refused}`
            : `Only TypeScript refuses the played move: ${result.error}`
        );
      }
      if (!result.success || data.refused) {
        report.stopped.push(`${game}, step ${step} (${data.played.type})`);
        engine = null;
      }
    }
    step += 1;
  }
  process.stdout.write(`${JSON.stringify(report)}\n`);
}

void main();
