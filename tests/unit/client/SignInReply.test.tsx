import { type InternalAxiosRequestConfig } from 'axios';
import { act, renderHook } from '@testing-library/react';
import { AuthProvider, useAuth } from '../../../src/client/contexts/AuthContext';
import api from '../../../src/client/services/api';

const original = api.defaults.adapter;
const token = (userId: string) => `header.${btoa(JSON.stringify({ userId }))}.example`;
const user = { id: 'alice', username: 'Alice', email: 'alice@example.test' };
const data = { user, accessToken: token(user.id) };

function reply(body: unknown) {
  const post = jest.fn(async (config: InternalAxiosRequestConfig) => ({
    status: 200,
    statusText: 'OK',
    headers: {},
    config,
    data: body,
  }));
  api.defaults.adapter = post;
  return post;
}

beforeEach(() => localStorage.clear());
afterEach(() => {
  if (original === undefined) delete api.defaults.adapter;
  else api.defaults.adapter = original;
  localStorage.clear();
});

describe.each(['login', 'register'] as const)('%s response', (action) => {
  function form() {
    const { result } = renderHook(() => useAuth(), { wrapper: AuthProvider });
    const submit = () =>
      action === 'login'
        ? result.current.login(user.email, 'example')
        : result.current.register(user.email, user.username, 'example', 'example');
    return { result, submit };
  }

  it.each([
    ['missing body', null],
    ['missing confirmation', { data }],
    ['negative confirmation', { success: false, data }],
    ['non-boolean confirmation', { success: 'true', data }],
    ['contradictory error', { success: true, error: { message: 'internal' }, data }],
    ['missing player', { success: true, data: { accessToken: data.accessToken } }],
    [
      'empty player identity',
      { success: true, data: { user: { id: '' }, accessToken: token('') } },
    ],
    ['missing token', { success: true, data: { user } }],
    ['empty token', { success: true, data: { user, accessToken: '' } }],
    ['object token', { success: true, data: { user, accessToken: {} } }],
    ['unreadable token', { success: true, data: { user, accessToken: 'undefined' } }],
    [
      'truncated token',
      {
        success: true,
        data: { user, accessToken: data.accessToken.split('.').slice(0, 2).join('.') },
      },
    ],
    ['different player', { success: true, data: { user, accessToken: token('bob') } }],
  ] as const)('rejects %s without opening a session or retrying', async (_, body) => {
    const post = reply(body);
    const { result, submit } = form();
    await act(async () => {
      await expect(submit()).rejects.toThrow(
        action === 'login' ? /confirm sign-in/i : /try signing in before registering again/i
      );
    });
    expect(result.current.user).toBeNull();
    expect(result.current.isLoading).toBe(false);
    expect(localStorage.getItem('token')).toBeNull();
    expect(post).toHaveBeenCalledTimes(1);
  });

  it('keeps a confirmed session if another response names two different players', async () => {
    const { result, submit } = form();
    reply({ success: true, data });
    await act(submit);
    expect(result.current.user).toEqual(user);
    expect(localStorage.getItem('token')).toBe(data.accessToken);
    reply({ success: true, data: { user, accessToken: token('bob') } });
    await act(async () => {
      await expect(submit()).rejects.toThrow();
    });
    expect(result.current.user).toEqual(user);
    expect(localStorage.getItem('token')).toBe(data.accessToken);
  });
});
