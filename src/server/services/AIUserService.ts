import { getDatabaseClient } from '../database/connection';
import { logger } from '../utils/logger';
import { INTERNAL_EMAIL_DOMAIN } from '../../shared/validation/schemas';

const AI_USER_EMAIL = `ai${INTERNAL_EMAIL_DOMAIN}`;
const AI_USERNAME = 'RingRift AI';
const AI_PASSWORD_PLACEHOLDER = 'AI_USER_NO_LOGIN';

/** History verification must never create an account while reading. */
export async function findAIUserId(): Promise<string | undefined> {
  const db = getDatabaseClient();
  if (!db) throw new Error('Database not available');
  return (await db.user.findUnique({ where: { email: AI_USER_EMAIL }, select: { id: true } }))?.id;
}

/**
 * Ensure there is a dedicated User row representing the system AI.
 *
 * This allows us to persist AI moves in the Move table using a
 * legitimate playerId while keeping the Prisma schema unchanged.
 */
export async function getOrCreateAIUser() {
  const prisma = getDatabaseClient();
  if (!prisma) {
    throw new Error('Database not available');
  }

  let user = await prisma.user.findUnique({ where: { email: AI_USER_EMAIL } });
  if (user) {
    return user;
  }

  try {
    user = await prisma.user.create({
      data: {
        email: AI_USER_EMAIL,
        username: AI_USERNAME,
        passwordHash: AI_PASSWORD_PLACEHOLDER,
        role: 'USER',
        rating: 1500,
        isActive: true,
        emailVerified: true,
      },
    });
  } catch (err) {
    if ((err as { code?: unknown } | null)?.code === 'P2002') {
      const existing = await prisma.user.findUnique({ where: { email: AI_USER_EMAIL } });
      if (existing) {
        return existing;
      }
    }
    throw err;
  }

  logger.info('AI system user created', { userId: user.id, email: AI_USER_EMAIL });
  return user;
}
