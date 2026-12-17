/**
 * The AI circuit breaker opens on service failures, not on requests the
 * service rejected as invalid. One breaker serves every caller (hosted
 * games and the unauthenticated sandbox), so counting 4xx replies let five
 * bad sandbox requests switch off AI for every hosted game for a minute.
 */
import { CircuitBreaker } from '../../src/server/services/AIServiceClient';

const failWith = (aiErrorType: string) => async () => {
  throw Object.assign(new Error(`AI Service failed: ${aiErrorType}`), { aiErrorType });
};

describe('CircuitBreaker and rejected requests', () => {
  it('stays closed after many 4xx (client_error) replies', async () => {
    const breaker = new CircuitBreaker();
    for (let i = 0; i < 10; i++) {
      await expect(breaker.execute(failWith('client_error'))).rejects.toThrow(/client_error/);
    }
    expect(breaker.getStatus().state).toBe('closed');
    await expect(breaker.execute(async () => 'move')).resolves.toBe('move');
  });

  it('still opens after five service failures', async () => {
    const breaker = new CircuitBreaker();
    for (const type of ['server_error', 'timeout', 'connection_refused', 'overloaded', 'unknown']) {
      await expect(breaker.execute(failWith(type))).rejects.toThrow();
    }
    expect(breaker.getStatus().state).toBe('open');
    await expect(breaker.execute(async () => 'move')).rejects.toThrow(/Circuit breaker is open/);
  });
});
