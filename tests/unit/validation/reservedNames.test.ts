import { deletedAccountData } from '../../../src/server/utils/deletedUsers';
import { RegisterSchema, UpdateProfileSchema } from '../../../src/shared/validation/schemas';

const register = (fields: object) =>
  RegisterSchema.safeParse({
    username: 'player_one',
    email: 'one@test.example',
    password: 'Password123',
    confirmPassword: 'Password123',
    ...fields,
  });
const placeholder = deletedAccountData('cmy1wnxsw0000eecd3hmub279');

describe('names and addresses the server gives out itself', () => {
  it.each([
    ['username', placeholder.username],
    ['username', placeholder.username.toLowerCase()],
    ['username', placeholder.username.toUpperCase()],
    ['email', placeholder.email],
    ['email', ` ${placeholder.email.toUpperCase()} `],
    ['email', 'ai@ringrift.internal'],
  ])('refuses the %s "%s" at sign-up and in the profile', (field, value) => {
    for (const result of [
      register({ [field]: value }),
      UpdateProfileSchema.safeParse({ [field]: value }),
    ]) {
      expect(result.success).toBe(false);
      expect(result.error?.issues.map((issue) => issue.path)).toEqual([[field]]);
    }
  });

  it.each([
    ['username', 'DeletedPlayer'],
    ['username', 'NotDeletedPlayer_1'],
    ['email', 'deleted+me@test.example'],
    ['email', 'someone@example.invalid'],
    ['email', 'ai@ringrift.internal.example'],
  ])('still accepts the %s "%s"', (field, value) => {
    expect(register({ [field]: value }).success).toBe(true);
    expect(UpdateProfileSchema.safeParse({ [field]: value }).success).toBe(true);
  });
});
