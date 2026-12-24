import { runWithTimeout } from '../../../src/shared/utils/timeout';
import { createCancellationSource } from '../../../src/shared/utils/cancellation';

describe('shared/utils/timeout reasonless cancellation and error isolation', () => {
  it('maps reasonless cancel() + throwIfCanceled() to a canceled result instead of rethrowing', async () => {
    const source = createCancellationSource();
    const now = jest.fn().mockReturnValueOnce(100).mockReturnValueOnce(125);

    const result = await runWithTimeout(
      async () => {
        source.cancel();
        source.token.throwIfCanceled('aborted without reason');
        return 'never';
      },
      { timeoutMs: 5_000, now }
    );

    expect(result).toEqual({
      kind: 'canceled',
      durationMs: 25,
      cancellationReason: undefined,
    });
  });

  it('rethrows a domain error with isTimeout=true instead of masking it as runWithTimeout timeout', async () => {
    const domainError = Object.assign(new Error('upstream gateway timeout'), {
      isTimeout: true,
    });

    await expect(
      runWithTimeout(
        async () => {
          throw domainError;
        },
        { timeoutMs: 5_000 }
      )
    ).rejects.toBe(domainError);
  });
});
