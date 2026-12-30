import { useMemo } from 'react';
import type { GameState } from '../../../shared/types/game';
import type { ClientSandboxEngine } from '../../sandbox/ClientSandboxEngine';
import { TurnGuidePanel, type TurnGuidePanelProps } from '../game/TurnGuidePanel';
import { describeLastTurn } from '../game/turnGuide';
import { lastTurnScore } from './lastTurnScore';

interface Props extends Omit<TurnGuidePanelProps, 'lastTurn' | 'phase'> {
  state: GameState;
  engine: Pick<ClientSandboxEngine, 'getStateAtMoveIndex'> | null;
  nameOf: (seat: number) => string;
  paused: boolean;
  playing: boolean;
  showLastTurn: boolean;
  beginner: boolean;
}

export function SandboxTurnGuide({
  state,
  engine,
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
        showLastTurn ? describeLastTurn(state.moveHistory, state.currentPlayer, nameOf) : null
      }
    >
      {score && <p className="text-pretty font-medium">{score}</p>}
      {children}
    </TurnGuidePanel>
  );
}
