import { gameApi } from '../../../src/client/services/api';
import { extractErrorMessage } from '../../../src/client/utils/errorReporting';

const game = {
  boardType: 'square8',
  maxPlayers: 2,
  isRated: false,
  isPrivate: true,
  timeControl: { initialTime: 900, increment: 10, type: 'rapid' },
} as const;

describe('Game creation when the response is lost', () => {
  afterEach(() => {
    jest.restoreAllMocks();
  });

  it.each(['timeout', 'error'])(
    'bounds the request and leaves the decision to retry to the player on %s',
    async (event) => {
      // Use the real API client and Axios adapter. No request leaves the test.
      let timeout: number | undefined;
      const send = jest.spyOn(XMLHttpRequest.prototype, 'send').mockImplementation(function (
        this: XMLHttpRequest
      ) {
        timeout = this.timeout;
        this.dispatchEvent(new ProgressEvent(event));
      });

      const error = await gameApi.createGame(game).catch((reason: unknown) => reason);
      expect(send).toHaveBeenCalledTimes(1);
      expect(extractErrorMessage(error, 'Failed to start a game')).toBe(
        'Could not confirm the new game. Check your games before trying again.'
      );
      expect(timeout).toBe(30_000);
    }
  );

  it.each([
    [502, '<html><body>502 Bad Gateway</body></html>'],
    [502, JSON.stringify({ message: 'Unable to reach the origin service' })],
    [504, ''],
  ])('does not take a %s from a gateway as a refusal: "%s"', async (status, responseText) => {
    const send = jest.spyOn(XMLHttpRequest.prototype, 'send').mockImplementation(function (
      this: XMLHttpRequest
    ) {
      Object.defineProperties(this, {
        status: { value: status },
        responseText: { value: responseText },
      });
      this.dispatchEvent(new ProgressEvent('loadend'));
    });
    const error = await gameApi.createGame(game).catch((reason: unknown) => reason);
    expect(send).toHaveBeenCalledTimes(1);
    expect(extractErrorMessage(error, 'Failed to start a game')).toBe(
      'Could not confirm the new game. Check your games before trying again.'
    );
  });

  it('keeps an explicit server refusal instead of suggesting the game might exist', async () => {
    const send = jest.spyOn(XMLHttpRequest.prototype, 'send').mockImplementation(function (
      this: XMLHttpRequest
    ) {
      Object.defineProperties(this, {
        status: { value: 422 },
        responseText: { value: JSON.stringify({ error: { message: 'Unsupported time control' } }) },
      });
      this.dispatchEvent(new ProgressEvent('loadend'));
    });
    const error = await gameApi.createGame(game).catch((reason: unknown) => reason);
    expect(send).toHaveBeenCalledTimes(1);
    expect(extractErrorMessage(error, 'Failed to start a game')).toBe('Unsupported time control');
  });
});
