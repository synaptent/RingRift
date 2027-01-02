import type { PrismaClient } from '@prisma/client';
import { withQueryTimeoutStrict } from '../../database/connection';
import { ErrorCodes } from '../../errors';
import { createError } from '../../middleware/errorHandler';
import { p2002Target } from '../../utils/prismaErrors';
import { usernameIgnoringCase } from '../../utils/usernames';
import { isReservedUsername, USERNAME_NOT_AVAILABLE } from '../../../shared/validation/schemas';

/** Change the username or email address of an account. `email` is already normalized. */
export async function updateProfile(
  prisma: PrismaClient,
  userId: string,
  { username, email }: { username: string | undefined; email: string | undefined }
) {
  const currentResult = await withQueryTimeoutStrict(
    prisma.user.findUnique({ where: { id: userId }, select: { email: true, username: true } })
  );
  if (!currentResult.success) {
    throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
  }
  const emailChanged = Boolean(email) && currentResult.data?.email !== email;
  const usernameChanged = !!username && currentResult.data?.username !== username;

  // A name the account already has stays allowed, whatever the rules for new ones
  if (usernameChanged) {
    if (isReservedUsername(username)) {
      throw createError(USERNAME_NOT_AVAILABLE, 400, ErrorCodes.VALIDATION_INVALID_REQUEST);
    }

    // Check if username is already taken (exclude soft-deleted users)
    const usernameCheckResult = await withQueryTimeoutStrict(
      prisma.user.findFirst({
        where: {
          username: usernameIgnoringCase(username),
          NOT: { id: userId },
          deletedAt: null,
        },
      })
    );

    if (!usernameCheckResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    if (usernameCheckResult.data) {
      throw createError('Username already taken', 409, 'USERNAME_EXISTS');
    }
  }

  // Check if email is already taken (if provided, exclude soft-deleted users)
  if (email) {
    const emailCheckResult = await withQueryTimeoutStrict(
      prisma.user.findFirst({
        where: {
          email,
          NOT: { id: userId },
          deletedAt: null,
        },
      })
    );

    if (!emailCheckResult.success) {
      throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
    }

    if (emailCheckResult.data) {
      throw createError('Email already registered', 409, 'EMAIL_EXISTS');
    }
  }

  let updateResult;
  try {
    updateResult = await withQueryTimeoutStrict(
      prisma.user.update({
        where: { id: userId },
        data: {
          ...(usernameChanged && { username }),
          ...(email && { email }),
          // Links sent to the old address must not confirm the new one. The
          // sent date is cleared too: nothing was sent to the new address, so
          // the account must not be removed for staying unconfirmed.
          ...(emailChanged && {
            emailVerified: false,
            verificationToken: null,
            verificationTokenExpires: null,
            verificationEmailSentAt: null,
            passwordResetToken: null,
            passwordResetExpires: null,
          }),
          updatedAt: new Date(),
        },
        select: {
          id: true,
          email: true,
          username: true,
          role: true,
          rating: true,
          gamesPlayed: true,
          gamesWon: true,
          createdAt: true,
          lastLoginAt: true,
          emailVerified: true,
          isActive: true,
        },
      })
    );
  } catch (err: unknown) {
    // Prisma P2002 = unique constraint violation: another request took the
    // username/email between the pre-checks above and this update.
    if (
      err &&
      typeof err === 'object' &&
      'code' in err &&
      (err as { code: unknown }).code === 'P2002'
    ) {
      const target = p2002Target((err as { meta?: unknown }).meta);
      const isEmail = target.some((t) => t.includes('email'));
      const isUsername = target.some((t) => t.includes('username'));
      if (isEmail && !isUsername) {
        throw createError('Email already registered', 409, 'EMAIL_EXISTS');
      }
      if (isUsername && !isEmail) {
        throw createError('Username already taken', 409, 'USERNAME_EXISTS');
      }
      // Target absent or ambiguous: fall back on the field being changed.
      if (email && !username) {
        throw createError('Email already registered', 409, 'EMAIL_EXISTS');
      }
      throw createError('Username already taken', 409, 'USERNAME_EXISTS');
    }
    throw err;
  }

  if (!updateResult.success) {
    throw createError('Database query timed out', 504, ErrorCodes.SERVER_GATEWAY_TIMEOUT);
  }

  return updateResult.data;
}
