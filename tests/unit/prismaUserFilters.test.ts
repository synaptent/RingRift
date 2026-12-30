import { usernameIgnoringCase } from '../../src/server/utils/usernames';
import { mockDb, prismaStub, resetPrismaMockDb } from '../utils/prismaTestUtils';

describe('synthetic user queries used by the profile and registration routes', () => {
  const find = prismaStub.user.findFirst;
  const current = {
    id: 'self',
    username: 'First',
    email: 'a@example.test',
    createdAt: new Date(0),
  };
  const other = { ...current, id: 'other', username: 'Two_A', email: 'b@example.test' };

  beforeEach(() => {
    resetPrismaMockDb();
    mockDb.users.push(current, other);
  });
  afterEach(resetPrismaMockDb);

  it('matches the profile filter while ignoring self and deleted rows', async () => {
    const lookup = (name: string) =>
      find({
        where: { username: usernameIgnoringCase(name), NOT: { id: current.id }, deletedAt: null },
      });
    expect(await lookup('two_a')).toBe(other);
    expect(await lookup('twoXa')).toBeNull();
    expect(await lookup('FIRST')).toBeNull();
    mockDb.users[1] = { ...other, deletedAt: new Date(1) };
    expect(await lookup('two_a')).toBeNull();
  });

  it('applies the active-account filter to both registration alternatives', async () => {
    const query = (email: string, name: string) =>
      find({
        where: { OR: [{ email }, { username: usernameIgnoringCase(name) }], deletedAt: null },
      });
    mockDb.users[0] = { ...current, deletedAt: new Date(1) };
    expect(await query(current.email, 'TWO_A')).toBe(other);
    expect(await query(other.email, 'FIRST')).toBe(other);
    expect(await query(current.email, 'FIRST')).toBeNull();
  });

  it('honours each alternative without combining fields from different branches', async () => {
    expect(await find({ where: { OR: [{ email: current.email }, { email: other.email }] } })).toBe(
      current
    );
    expect(
      await find({ where: { OR: [{ email: current.email, username: other.username }] } })
    ).toBeNull();
    expect(await find({ where: { OR: [] } })).toBeNull();
    expect(await find({ where: { id: other.id, OR: [{ email: current.email }] } })).toBeNull();
  });

  it('only folds case for insensitive filters and unescapes literal username characters', async () => {
    const username = 'A_%\\B';
    const literal = { ...other, username };
    mockDb.users[1] = literal;
    const query = (filter: string | { equals: string; mode?: string }) =>
      find({ where: { OR: [{ email: 'none@example.test' }, { username: filter }] } });
    expect(await query(usernameIgnoringCase(username.toLowerCase()))).toBe(literal);
    expect(await query('FIRST')).toBeNull();
    expect(await query({ equals: 'FIRST' })).toBeNull();
    expect(await query('First')).toBe(current);
  });
});
