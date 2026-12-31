import { useMemo } from 'react';
import { formatPosition } from '../../../shared/engine/notation';
import { storedKey } from '../../../shared/engine/positionKeys';
import { positionsEqual, type GameState, type Position } from '../../../shared/types/game';
import type { ClientSandboxEngine } from '../../sandbox/ClientSandboxEngine';
import { TurnGuidePanel, type TurnGuidePanelProps } from '../game/TurnGuidePanel';
import { describeLastTurn } from '../game/turnGuide';
import { lastTurnScore } from './lastTurnScore';

interface Props extends Omit<TurnGuidePanelProps, 'lastTurn' | 'phase'> {
  state: GameState;
  engine: Pick<ClientSandboxEngine, 'getStateAtMoveIndex'> | null;
  placementTargets?: readonly Position[];
  nameOf: (seat: number) => string;
  paused: boolean;
  playing: boolean;
  showLastTurn: boolean;
  beginner: boolean;
}

/** Only replace a simple placement and move. Keep the full recap for jumps, lines and claims. */
function takeoverMove(state: GameState, engine: NonNullable<Props['engine']>) {
  const { moveHistory: moves, currentPlayer: you } = state;
  if (state.gameStatus !== 'active' || state.currentPhase !== 'ring_placement') return null;
  let end = moves.length - 1;
  const player = moves[end]?.player;
  if (player === you || !state.players.some((p) => p.playerNumber === player && p.type === 'ai')) {
    return null;
  }
  while (
    end >= 0 &&
    moves[end].player === player &&
    (moves[end].type === 'no_line_action' || moves[end].type === 'no_territory_action')
  ) {
    end--;
  }
  const move = moves[end];
  const placement = moves[end - 1];
  if (
    move?.type !== 'move_stack' ||
    move.player !== player ||
    !move.from ||
    move.leaves ||
    placement?.type !== 'place_ring' ||
    placement.player !== player ||
    (placement.placementCount ?? 1) !== 1 ||
    !positionsEqual(placement.to, move.from)
  )
    return null;

  // The live board now has a marker here. A placement alone cannot tell us whose stack it was.
  const before = engine.getStateAtMoveIndex(end - 1);
  if (
    !before ||
    before.id !== state.id ||
    before.currentPlayer !== player ||
    before.currentPhase !== 'ring_placement' ||
    before.moveHistory.length !== end - 1
  )
    return null;
  const { stacks } = before.board;
  const stack = stacks.get(storedKey(stacks, placement.to, before.boardType));
  return stack?.controllingPlayer === you ? move : null;
}

export function SandboxTurnGuide({
  state,
  engine,
  placementTargets = [],
  nameOf,
  guide,
  paused,
  playing,
  showLastTurn,
  beginner,
  children,
  ...panel
}: Props) {
  const explain = beginner && showLastTurn && !playing && !paused;
  const score = useMemo(
    () =>
      explain && engine ? lastTurnScore(state, (step) => engine.getStateAtMoveIndex(step)) : null,
    [explain, engine, state]
  );
  const move = useMemo(
    () => (explain && engine ? takeoverMove(state, engine) : null),
    [explain, engine, state]
  );
  let takeover: string | null = null;
  if (move) {
    takeover = `${nameOf(move.player)} put its ring on top, so it could move your stack.`;
    // Landing on a marker can cost the computer its top ring and return control to you.
    const { stacks } = state.board;
    const stack = stacks.get(storedKey(stacks, move.to, state.boardType));
    if (
      stack?.controllingPlayer === move.player &&
      placementTargets.some((target) => positionsEqual(target, move.to))
    ) {
      const cell = formatPosition(move.to, {
        boardType: state.boardType,
        squareRankFromBottom: true,
      });
      takeover += ` To take it back, press the stack on ${cell}, then press it again.`;
    }
  }
  return (
    <TurnGuidePanel
      {...panel}
      phase={state.currentPhase}
      guide={
        paused
          ? {
              // The board finishes the turn on show.
              title: playing ? 'Pausing after this turn' : 'Paused',
              text: 'Press Play to go on, or Next move to see one move at a time.',
              topic: null,
            }
          : guide
      }
      lastTurn={
        showLastTurn
          ? takeover ?? describeLastTurn(state.moveHistory, state.currentPlayer, nameOf)
          : null
      }
    >
      {score && <p className="text-pretty font-medium">{score}</p>}
      {children}
    </TurnGuidePanel>
  );
}
