import type { GameState, Move } from '../../shared/types/game';
import { getValidMoves, processTurn } from '../../shared/engine/orchestration/turnOrchestrator';
import { matchServiceMove } from '../../shared/engine/serviceMove';
import { pointsOf, usesMultiplierScoring } from '../../shared/engine/multiplierScoring';

const bookkeeping = {
  no_line_action_required: 'no_line_action',
  no_territory_action_required: 'no_territory_action',
  no_placement_action_required: 'no_placement_action',
  no_movement_action_required: 'no_movement_action',
} as const;

function gain(state: GameState, seat: number) {
  const player = state.players.find((p) => p.playerNumber === seat);
  if (!player) return 0;
  const points = usesMultiplierScoring(state) ? pointsOf(state)[seat - 1] : player.eliminatedRings;
  return points + player.territorySpaces / 2;
}

// Score two possible turns from the same position, never the other player's reply.
// Leave required records and the actual application of every decision to the host.
function sample(start: GameState, choices: readonly Move[], random: () => number) {
  let state = start;
  const seat = start.currentPlayer;
  const steps: Move[] = [];
  for (let n = 0; n < 64 && choices.length; n++) {
    const stop = choices.find((m) => m.type === 'skip_capture');
    const move =
      choices.length === 1
        ? choices[0]
        : stop && random() < 0.7
          ? stop
          : choices[Math.floor(random() * choices.length)];
    if (!move.type.startsWith('no_')) steps.push(move);
    const r = processTurn(state, move, { replayCompatibility: true });
    const next = r.nextState;
    state =
      next.moveHistory.length === state.moveHistory.length
        ? { ...next, moveHistory: [...state.moveHistory, move] }
        : next;
    if (
      state.gameStatus !== 'active' ||
      state.currentPlayer !== seat ||
      state.currentPhase === 'ring_placement'
    ) {
      const value =
        state.gameStatus !== 'active' && state.winner != null
          ? state.winner === seat
            ? Infinity
            : -Infinity
          : gain(state, seat) - gain(start, seat);
      return { steps, value };
    }
    const pending = r.pendingDecision;
    const required =
      pending && pending.type in bookkeeping
        ? bookkeeping[pending.type as keyof typeof bookkeeping]
        : undefined;
    choices = required
      ? [
          {
            id: 'preview',
            type: required,
            player: seat,
            to: { x: 0, y: 0 },
            timestamp: new Date(0),
            thinkTime: 0,
            moveNumber: state.moveHistory.length + 1,
          },
        ]
      : pending?.options.length
        ? pending.options
        : getValidMoves(state);
  }
  return undefined;
}

/** One plan per practice board. Only ever return a current, legal host move. */
export class BestOfTwo {
  private rest: Move[] = [];
  constructor(private readonly random: () => number) {}
  reset() {
    this.rest = [];
  }
  fresh() {
    return new BestOfTwo(this.random);
  }
  choose(state: GameState, options: readonly Move[]): Move | undefined {
    if (!options.length) return;
    if (options.length === 1 && options[0].type.startsWith('no_')) return options[0];
    const next = this.rest.shift();
    if (next && state.currentPhase !== 'ring_placement') {
      const approved = matchServiceMove(next, options);
      if (approved) return approved;
    }
    this.reset();
    if (options.length === 1) return options[0];
    const a = sample(state, options, this.random);
    const b = sample(state, options, this.random);
    const best = !a || (b && b.value > a.value) ? b : a;
    if (!best?.steps.length) return options[0];
    const [head, ...rest] = best.steps;
    this.rest = rest;
    return head;
  }
}
