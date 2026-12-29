import { scoreEnding } from './scoreEnding';
import type { GameResult, GameState } from '../../shared/types/game';
import { pointsTarget, usesMultiplierScoring } from '../../shared/engine/multiplierScoring';
import { usesLandTarget } from '../../shared/engine/core';
import { countsRealMoves, endedWithoutRealMove } from '../../shared/engine/realMoves';
import { departedSeats, playsOnAfterDeparture } from '../../shared/engine/departures';

export interface GameResultTextInput {
  result: Pick<GameResult, 'reason' | 'winner' | 'finalScore' | 'finalRanking'>;
  /** Every seat, with the name shown on this screen ("You" for the one person here). */
  players: readonly { playerNumber: number; username: string }[];
  /** The seat of the one person at this screen. Absent for watchers and shared screens. */
  you?: number | undefined;
  gameState?:
    | (Pick<GameState, 'board' | 'players' | 'victoryThreshold' | 'territoryVictoryMinimum'> &
        Partial<Pick<GameState, 'rulesOptions' | 'moveHistory' | 'turnPoints'>>)
    | undefined;
  lpsRoundsRequired?: number | undefined;
}

export interface GameResultText {
  title: string;
  reason: string;
  /** The score that decided the game, when one did. */
  decidedBy: 'rings' | 'points' | 'territory' | null;
}

const total = (values: Record<number, number>) =>
  Object.values(values).reduce((sum, value) => sum + value, 0);

const spaces = (n: number) => `${n} ${n === 1 ? 'space' : 'spaces'}`;

/** Who won and why, in words a first-time player can follow. */
export function describeGameResult({
  result,
  players,
  you,
  gameState,
  lpsRoundsRequired = 3,
}: GameResultTextInput): GameResultText {
  const { reason, winner, finalScore } = result;
  const youWon = winner !== undefined && winner === you;
  const youLost = winner !== undefined && you !== undefined && !youWon;
  const two = players.length === 2;
  const name = players.find((player) => player.playerNumber === winner)?.username;
  const who = youWon ? 'You' : name === 'Computer' ? 'The computer' : (name ?? `Player ${winner}`);
  const say = (text: string, decidedBy: GameResultText['decidedBy'] = null): GameResultText => ({
    title: youWon ? 'You won' : youLost ? 'You lost' : `${who} won`,
    reason: text,
    decidedBy,
  });

  if (reason === 'draw') {
    return { title: 'A draw', reason: 'The game ended level.', decidedBy: null };
  }
  if (winner === undefined) {
    return reason === 'abandonment'
      ? {
          title: 'Game abandoned',
          reason: 'The game was left unfinished, so nobody won.',
          decidedBy: null,
        }
      : { title: 'Game over', reason: 'The game ended without a winner.', decidedBy: null };
  }

  // With three or four, the others play on until one player is left (RR-CANON-R185).
  if (
    (reason === 'timeout' || reason === 'resignation' || reason === 'abandonment') &&
    gameState &&
    playsOnAfterDeparture(gameState)
  ) {
    return say(
      youLost
        ? `${who} was the last player left.`
        : 'Everyone else left the game or ran out of time.'
    );
  }

  const quiet = gameState !== undefined && endedWithoutRealMove(gameState);
  const land = finalScore.territorySpaces[winner] ?? 0;
  const othersLand = total(finalScore.territorySpaces) - land;
  const out = finalScore.ringsEliminated[winner] ?? 0;

  switch (reason) {
    case 'ring_elimination': {
      if (gameState && usesMultiplierScoring(gameState)) {
        const scoring = scoreEnding(result, gameState);
        if (scoring === 'ring_tiebreak' || quiet) break;
        if (scoring !== 'points') return say('The deciding score could not be confirmed.');
        const seat = gameState.players.findIndex((p) => p.playerNumber === winner);
        const points = gameState.turnPoints?.points[seat];
        return say(
          `${who} scored ${points} points. The first to ${pointsTarget(gameState)} wins.`,
          'points'
        );
      }
      const target = gameState?.victoryThreshold;
      // A blocked game can also be decided on rings, below the target.
      if (target !== undefined && out < target) break;
      return say(
        `${who} got ${out} rings out of the game.` +
          (target === undefined ? '' : ` The first to ${target} wins.`),
        'rings'
      );
    }
    case 'territory_control': {
      const target = gameState?.territoryVictoryMinimum;
      const alone = gameState !== undefined && usesLandTarget(gameState);
      if ((target !== undefined && land < target) || (!alone && land <= othersLand)) break;
      return say(
        `${who} claimed ${spaces(land)} of territory` +
          (target === undefined ? '' : `, and ${target} wins`) +
          (two || alone
            ? '.'
            : `${target === undefined ? ',' : ' with'} more than everyone else together.`),
        'territory'
      );
    }
    case 'last_player_standing': {
      if (!gameState) return say(`${who} ${youWon ? 'were' : 'was'} the last one able to move.`);
      if (quiet || gameState.board.stacks.size === 0) break;
      const ringsLeft = new Set(
        gameState.players.filter((player) => player.ringsInHand > 0).map((p) => p.playerNumber)
      );
      for (const stack of gameState.board.stacks.values()) {
        for (const ring of stack.rings) ringsLeft.add(ring);
      }
      if (ringsLeft.size === 1 && ringsLeft.has(winner)) {
        return say(
          two
            ? youWon
              ? 'Your opponent has no rings left.'
              : youLost
                ? 'You have no rings left.'
                : `Only ${name ?? who} has rings left.`
            : `Nobody else has any rings left.`
        );
      }
      if (countsRealMoves(gameState)) {
        return say(
          `For ${lpsRoundsRequired} full rounds, only ${youWon ? 'you' : who === 'The computer' ? 'the computer' : who} made real moves.`
        );
      }
      return say(
        `For ${lpsRoundsRequired} full rounds, only ${youWon ? 'you' : who === 'The computer' ? 'the computer' : who} could place, move or capture.`
      );
    }
    case 'timeout':
      return say(
        youWon && two
          ? 'Your opponent ran out of time.'
          : youLost && two
            ? 'You ran out of time.'
            : 'A player ran out of time.'
      );
    case 'resignation':
      return say(
        youWon && two
          ? 'Your opponent resigned.'
          : youLost && two
            ? 'You resigned.'
            : 'A player resigned.'
      );
    case 'abandonment':
      return say(
        youWon && two
          ? 'Your opponent left the game.'
          : youLost && two
            ? 'You left the game.'
            : 'A player left the game.'
      );
  }

  // No stacks were left and nobody could place a ring, or a full round passed without a real move
  // (RR-CANON-R174): the scores decide.
  // R185 keeps all territory in the threshold check above. Only players who
  // stayed can win the R173 tiebreak. Older local results omit the ranking.
  const stuck = quiet ? 'Nobody made a real move for a full round' : 'Nobody could play on';
  const left =
    result.finalRanking?.left ??
    (gameState?.moveHistory
      ? departedSeats({ ...gameState, moveHistory: gameState.moveHistory })
      : []);
  const nextBest = Math.max(
    0,
    ...players
      .filter((player) => player.playerNumber !== winner && !left.includes(player.playerNumber))
      .map((player) => finalScore.territorySpaces[player.playerNumber] ?? 0)
  );
  if (land > nextBest) {
    return say(
      left.length
        ? `${stuck}. ${who} claimed ${spaces(land)}, the most among players who stayed.`
        : `${stuck}, so the most territory wins. ${who} claimed ${spaces(land)}.`,
      'territory'
    );
  }
  const tied = left.length
    ? `${stuck}. The lead in territory was tied among players who stayed.`
    : `${stuck} and territory was level.`;
  return say(
    `${tied} Rings out come next, then markers, then the tied player who last completed a turn action.`
  );
}
