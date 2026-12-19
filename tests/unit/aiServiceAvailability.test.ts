/**
 * Unit tests for aiServiceAvailability.
 *
 * NOTE(owner): the cache in getSandboxAIServiceAvailable cannot be told apart
 * from no cache by these tests. isSandboxAIServiceAvailable always returns
 * true (src/client/utils/aiServiceAvailability.ts:12-14), the getter calls it
 * directly within the same module (:28), and the getter's only output is that
 * same true. No test here can tell apart the `cachedAvailability === null`
 * check and assignment (:27-29) or the reset (:36-38) from their absence. A
 * module-level mock of the inner call was not tried.
 *
 * NOTE(owner): the doc comment at :17-18 says the result is computed once "to
 * avoid repeated DOM/window checks"; the function at :12-14 performs no
 * check and returns true. Importers found with
 * `grep -rn "aiServiceAvailability" src`: src/client/sandbox/sandboxServiceMove.ts:5,
 * src/client/hooks/useSandboxAITracking.ts:27,
 * src/client/hooks/useSandboxEvaluation.ts:28,
 * src/client/hooks/useSandboxAIServiceStatus.ts:23 (and a comment mention at :9).
 */

import {
  getSandboxAIServiceAvailable,
  isSandboxAIServiceAvailable,
  resetSandboxAIServiceAvailabilityCache,
} from '../../src/client/utils/aiServiceAvailability';

describe('aiServiceAvailability', () => {
  beforeEach(() => {
    resetSandboxAIServiceAvailabilityCache();
  });

  it('isSandboxAIServiceAvailable returns true', () => {
    expect(isSandboxAIServiceAvailable()).toBe(true);
  });

  it('getSandboxAIServiceAvailable returns true on a fresh cache', () => {
    expect(getSandboxAIServiceAvailable()).toBe(true);
  });

  it('getSandboxAIServiceAvailable returns true on repeated calls', () => {
    expect(getSandboxAIServiceAvailable()).toBe(true);
    expect(getSandboxAIServiceAvailable()).toBe(true);
    expect(getSandboxAIServiceAvailable()).toBe(true);
  });

  it('returns true after the cache is reset', () => {
    getSandboxAIServiceAvailable();
    resetSandboxAIServiceAvailabilityCache();
    expect(getSandboxAIServiceAvailable()).toBe(true);
  });

  it('reset can be called twice in a row and returns nothing', () => {
    expect(resetSandboxAIServiceAvailabilityCache()).toBeUndefined();
    expect(resetSandboxAIServiceAvailabilityCache()).toBeUndefined();
    expect(getSandboxAIServiceAvailable()).toBe(true);
  });
});
