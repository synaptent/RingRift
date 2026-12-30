import api, { authApi } from '../../../src/client/services/api';

const account = { id: 'u1', username: 'Rowan' };
const token = 'header.' + btoa(JSON.stringify({ userId: account.id })) + '.synthetic';

describe('profile replies with a successful HTTP status', () => {
  const previousAdapter = api.defaults.adapter;
  let prior: string | null;
  let body: unknown;
  const sent = jest.fn();

  beforeEach(() => {
    prior = localStorage.getItem('token');
    localStorage.setItem('token', token);
    sent.mockClear();
    api.defaults.adapter = async (config) => {
      sent(config.method, config.url);
      return { config, status: 200, statusText: 'OK', headers: {}, data: body };
    };
  });

  afterEach(() => {
    if (previousAdapter === undefined) delete api.defaults.adapter;
    else api.defaults.adapter = previousAdapter;
    if (prior === null) localStorage.removeItem('token');
    else localStorage.setItem('token', prior);
  });

  const save = () => authApi.updateProfile({ username: account.username }, account.id);
  const invalid = [
    { label: 'missing status', fields: {} },
    { label: 'refusal', fields: { success: false } },
    { label: 'non-boolean success', fields: { success: 'true' } },
    { label: 'contradictory error', fields: { success: true, error: { message: 'rejected' } } },
  ];
  describe.each([
    { method: 'get', request: () => authApi.getProfile() },
    { method: 'put', request: save },
  ])('$method', ({ method, request }) => {
    it.each(invalid)('rejects $label even with a plausible user', async ({ fields }) => {
      body = { ...fields, data: { user: account } };
      await expect(request()).rejects.toThrow(/profile/i);
      expect(sent.mock.calls).toEqual([[method, '/users/profile']]);
    });
    it.each([
      undefined,
      null,
      {},
      { ...account, id: ' ' },
      { ...account, id: 3 },
      { ...account, username: '' },
      { ...account, username: {} },
    ])('rejects unreadable profile %j', async (user) => {
      body = { success: true, data: { user } };
      await expect(request()).rejects.toThrow(/profile/i);
    });
  });

  it.each([
    { ...account, id: 'u2' },
    { ...account, username: 'Previous' },
  ])('rejects mismatched save %j', async (user) => {
    body = { success: true, data: { user } };
    await expect(save()).rejects.toThrow(/confirm/i);
    expect(sent).toHaveBeenCalledTimes(1);
  });

  it('accepts the matching account on reads and writes', async () => {
    body = { success: true, data: { user: account } };
    await expect(authApi.getProfile()).resolves.toEqual(account);
    await expect(save()).resolves.toEqual(account);
  });

  it.each(invalid)('does not report deletion on $label', async ({ fields }) => {
    body = fields;
    await expect(authApi.deleteAccount(account.id)).rejects.toThrow(/confirm.*deletion/i);
    expect(sent.mock.calls).toEqual([['delete', '/users/me']]);
  });

  it('accepts the server deletion confirmation without a user payload', async () => {
    body = { success: true, message: 'Account deleted successfully' };
    await expect(authApi.deleteAccount(account.id)).resolves.toBeUndefined();
    expect(sent.mock.calls).toEqual([['delete', '/users/me']]);
  });
});
