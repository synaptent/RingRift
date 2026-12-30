import type { PlayerChoice } from '../../shared/types/game';

// Preserve the pulse long enough to see which stack pays. A click can win
// the race and must take exactly the same path as the automatic answer.
export const PAYMENT_PREVIEW_MS = 900;

export function solePayment(choice: PlayerChoice | null, gameId: string, player: number) {
  if (
    choice?.type !== 'ring_elimination' ||
    choice.gameId !== gameId ||
    choice.playerNumber !== player ||
    choice.options.length !== 1
  ) {
    return null;
  }
  const [option] = choice.options;
  return option?.moveId && option.stackPosition && option.ringsToEliminate > 0 ? option : null;
}
