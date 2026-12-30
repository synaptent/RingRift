import axios, { type AxiosResponse, type InternalAxiosRequestConfig } from 'axios';
import { act, renderHook } from '@testing-library/react';
import { AuthProvider, useAuth } from '../../../src/client/contexts/AuthContext';
import api, { authApi } from '../../../src/client/services/api';

const adapter = api.defaults.adapter;
const token = (id: string) => `header.${btoa(JSON.stringify({ userId: id }))}.example`;
const answer = (config: InternalAxiosRequestConfig, id: string): AxiosResponse => ({
  config,
  status: 200,
  statusText: 'OK',
  headers: {},
  data: { success: true, data: { user: { id }, accessToken: token(id) } },
});

beforeEach(() => {
  jest.useFakeTimers({ doNotFake: ['queueMicrotask'] });
  localStorage.clear();
});

afterEach(() => {
  if (adapter === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = adapter;
  jest.useRealTimers();
  localStorage.clear();
});

describe.each(['login', 'register'] as const)('a stalled %s', (action) => {
  it('releases the form, aborts once and ignores the reply after a manual sign-in', async () => {
    const requests: InternalAxiosRequestConfig[] = [];
    let finish!: () => void;
    api.defaults.adapter = async (config) => {
      requests.push(config);
      if (requests.length > 1) return answer(config, 'new');
      return new Promise((resolve) => {
        finish = () => resolve(answer(config, 'late'));
      });
    };
    const { result } = renderHook(() => useAuth(), { wrapper: AuthProvider });
    const outcome = jest.fn();
    const submission =
      action === 'login'
        ? result.current.login('a@example.test', 'example', true)
        : result.current.register('a@example.test', 'alice', 'example', 'example');
    const done = submission.then(
      () => outcome('signed in'),
      (error: Error) => outcome(error.message)
    );

    await act(async () => jest.advanceTimersByTimeAsync(14_999));
    expect(outcome).not.toHaveBeenCalled();
    expect(requests.map((r) => r.url)).toEqual(['/auth/' + action]);
    await act(async () => jest.advanceTimersByTimeAsync(1));
    expect(outcome).toHaveBeenCalledWith(
      expect.stringMatching(
        action === 'login' ? /sign-in timed out/i : /try signing in before registering again/i
      )
    );
    expect(requests[0].signal?.aborted).toBe(true);
    expect(requests).toHaveLength(1);
    expect(result.current.user).toBeNull();
    expect(localStorage.getItem('token')).toBeNull();

    await act(async () => result.current.login('b@example.test', 'example'));
    await act(async () => {
      finish();
      await done;
      await jest.advanceTimersByTimeAsync(16_000);
    });
    expect(requests).toHaveLength(2);
    expect(requests[1].signal?.aborted).toBe(false);
    expect(result.current.user?.id).toBe('new');
    expect(localStorage.getItem('token')).toBe(token('new'));
  });
});

it('never dispatches an expired registration when an earlier sign-out finally completes', async () => {
  let finish!: () => void;
  const held = jest.spyOn(axios, 'post').mockImplementationOnce(
    () =>
      new Promise((resolve) => {
        finish = () => resolve({});
      })
  );
  const posted = jest.fn(async (config: InternalAxiosRequestConfig) => answer(config, 'late'));
  api.defaults.adapter = posted;
  try {
    const signingOut = authApi.logout();
    const outcome = jest.fn();
    const submission = authApi.register('a@example.test', 'alice', 'example', 'example').then(
      () => outcome('created'),
      (error: Error) => outcome(error.message)
    );
    await jest.advanceTimersByTimeAsync(15_000);
    expect(held).toHaveBeenCalledTimes(1);
    expect(posted).not.toHaveBeenCalled();
    finish();
    await signingOut;
    await submission;
    await jest.advanceTimersByTimeAsync(1);
    expect(posted).not.toHaveBeenCalled();
    expect(outcome).toHaveBeenCalledWith(
      expect.stringMatching(/try signing in before registering again/i)
    );
  } finally {
    held.mockRestore();
  }
});
