/** The confirmation and password reset emails of an account, and what is stored once they were sent. */

import crypto from 'crypto';
import type { Request } from 'express';
import type { PrismaClient } from '@prisma/client';
import { sendVerificationEmail, sendPasswordResetEmail } from '../../utils/email';
import { httpLogger, redactEmail } from '../../utils/logger';

/**
 * Confirmation link expiry in milliseconds (7 days). As long as an unverified
 * account is kept by default, so that the link works until the account goes.
 */
export const VERIFICATION_TOKEN_EXPIRY_MS = 7 * 24 * 60 * 60 * 1000;

/** Password reset link expiry in milliseconds (1 hour). */
const PASSWORD_RESET_TOKEN_EXPIRY_MS = 60 * 60 * 1000;

/**
 * Send the confirmation email and record that it was sent. Only recorded
 * accounts are removed for staying unverified. Never rejects.
 */
export async function deliverVerificationEmail(
  req: Request,
  prisma: PrismaClient,
  user: { id: string; email: string },
  token: string
): Promise<void> {
  try {
    if (!(await sendVerificationEmail(user.email, token))) {
      throw new Error('Email was not sent');
    }
    await prisma.user.updateMany({
      where: { id: user.id, verificationToken: token },
      data: { verificationEmailSentAt: new Date() },
    });
  } catch (error) {
    httpLogger.error(req, 'Failed to send verification email', {
      userId: user.id,
      email: redactEmail(user.email),
      error: error instanceof Error ? error.message : String(error),
    });
  }
}

/**
 * Email a password reset link. Its token is stored only once the email was
 * accepted, so an unsent link never replaces one the owner already has. It is
 * stored only if the account still has the address it was sent to. Never rejects.
 */
export async function deliverPasswordResetEmail(
  req: Request,
  prisma: PrismaClient,
  user: { id: string; email: string }
): Promise<void> {
  try {
    const resetToken = crypto.randomBytes(32).toString('hex');
    if (!(await sendPasswordResetEmail(user.email, resetToken))) {
      throw new Error('Email was not sent');
    }
    await prisma.user.updateMany({
      where: { id: user.id, email: user.email },
      data: {
        passwordResetToken: resetToken,
        passwordResetExpires: new Date(Date.now() + PASSWORD_RESET_TOKEN_EXPIRY_MS),
      },
    });
  } catch (error) {
    httpLogger.error(req, 'Failed to send password reset email', {
      userId: user.id,
      email: redactEmail(user.email),
      error: error instanceof Error ? error.message : String(error),
    });
  }
}
