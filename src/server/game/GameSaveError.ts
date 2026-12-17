/** Already reported to the room. Do not classify as a rejected move. */
export class GameSaveError extends Error {
  constructor() {
    super(
      'The server could not confirm the save. Rejoin the game to resume from the last saved position.'
    );
    this.name = 'GameSaveError';
  }
}
