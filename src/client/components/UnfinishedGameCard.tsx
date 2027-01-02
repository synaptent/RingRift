import type { UnfinishedGame } from '../sandbox/unfinishedGame';
import { BOARD_CHOICES } from './BoardPicker';
import { Button } from './ui/Button';

function opponents({ seats, practice }: UnfinishedGame): string {
  if (seats.every((seat) => seat.type === 'human'))
    return seats.length === 2 ? 'two people' : `${seats.length} people`;
  if (seats.length > 2) return `${seats.length} players`;
  if (practice) return 'against Best of two';
  const level = seats.find((seat) => seat.type === 'ai')?.aiDifficulty;
  return level === undefined ? 'against the computer' : `against level ${level}`;
}

/** Offers the local game that a reload or a closed tab interrupted. */
export function UnfinishedGameCard({
  game,
  onContinue,
}: {
  game: UnfinishedGame;
  onContinue: () => void;
}) {
  const board = BOARD_CHOICES.find(({ value }) => value === game.boardType);
  return (
    <section className="flex flex-wrap items-center justify-between gap-x-8 gap-y-4 rounded-2xl border-2 border-line bg-raised p-5 sm:p-6">
      <div>
        <h2 className="text-2xl font-bold">Your game is still here</h2>
        <p className="max-w-[46ch] text-soft">
          {board?.name}, {opponents(game)}.{game.clock && ' The clock waits until you continue.'}
        </p>
      </div>
      <Button type="button" data-game-start="" onClick={onContinue}>
        Continue the game
      </Button>
    </section>
  );
}
