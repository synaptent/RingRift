import { SESClient, SendEmailCommand } from '@aws-sdk/client-ses';
import { logger } from './logger';
import { config } from '../config';

interface EmailOptions {
  to: string;
  subject: string;
  text: string;
  html?: string;
}

// Lazily initialized SES client
let sesClient: SESClient | null = null;

/**
 * Get or create the SES client
 */
function getSESClient(): SESClient | null {
  if (config.email.provider !== 'ses' || !config.email.ses) {
    return null;
  }

  if (!sesClient) {
    sesClient = new SESClient({
      region: config.email.ses.region,
      credentials: {
        accessKeyId: config.email.ses.accessKeyId,
        secretAccessKey: config.email.ses.secretAccessKey,
      },
    });
  }

  return sesClient;
}

/**
 * Send email via AWS SES
 */
async function sendViaSES(options: EmailOptions): Promise<boolean> {
  const client = getSESClient();
  if (!client) {
    logger.error('SES client not configured');
    return false;
  }

  const fromAddress = config.email.from || 'noreply@ringrift.ai';

  try {
    const command = new SendEmailCommand({
      Source: fromAddress,
      Destination: {
        ToAddresses: [options.to],
      },
      Message: {
        Subject: {
          Data: options.subject,
          Charset: 'UTF-8',
        },
        Body: {
          Text: {
            Data: options.text,
            Charset: 'UTF-8',
          },
          ...(options.html && {
            Html: {
              Data: options.html,
              Charset: 'UTF-8',
            },
          }),
        },
      },
    });

    const response = await client.send(command);
    logger.info('Email sent via SES', {
      messageId: response.MessageId,
    });
    return true;
  } catch (error) {
    logger.error('Failed to send email via SES', {
      errorType: error instanceof Error ? error.name : 'UnknownError',
    });
    return false;
  }
}

/**
 * Mock email sender for development/testing
 * Account links are sensitive even in local logs.
 */
async function sendViaMock(options: EmailOptions): Promise<boolean> {
  logger.info('Simulated email delivery', { hasHtml: !!options.html });

  // Simulate network delay outside of Jest tests
  if (!config.isTest) {
    await new Promise((resolve) => setTimeout(resolve, 100));
  }

  return true;
}

/**
 * Send an email using the configured provider
 *
 * Provider selection:
 * - 'ses': AWS Simple Email Service
 * - 'smtp': SMTP server (not yet implemented)
 * - 'mock': Log only (default for development)
 */
function hasHeaderInjection(value: string): boolean {
  return /[\r\n]/.test(value);
}

function getNormalizedPublicClientUrl(): string {
  return config.server.publicClientUrl.trim().replace(/\/+$/, '');
}

export const sendEmail = async (options: EmailOptions): Promise<boolean> => {
  if (
    typeof options.to !== 'string' ||
    !options.to.trim() ||
    hasHeaderInjection(options.to) ||
    typeof options.subject !== 'string' ||
    hasHeaderInjection(options.subject)
  ) {
    logger.error('Invalid email recipient or subject');
    return false;
  }

  const provider = config.email.provider;

  if (config.isProduction && provider !== 'ses') {
    logger.error('Email delivery requires a configured SES provider');
    return false;
  }

  switch (provider) {
    case 'ses':
      return sendViaSES(options);
    case 'mock':
      return sendViaMock(options);
    default:
      logger.error('Unsupported email provider');
      return false;
  }
};

/**
 * Send verification email
 */
export const sendVerificationEmail = async (email: string, token: string): Promise<boolean> => {
  if (typeof token !== 'string' || !token.trim()) {
    logger.error('Verification email token is required');
    return false;
  }
  const verificationLink = `${getNormalizedPublicClientUrl()}/verify-email?token=${encodeURIComponent(token)}`;

  return sendEmail({
    to: email,
    subject: 'Verify your RingRift account',
    text: `Please verify your email by clicking the following link: ${verificationLink}`,
    html: `
      <h1>Welcome to RingRift!</h1>
      <p>Please verify your email by clicking the link below:</p>
      <a href="${verificationLink}">Verify Email</a>
      <p>If you didn't create an account, you can safely ignore this email.</p>
    `,
  });
};

/**
 * Send password reset email
 */
export const sendPasswordResetEmail = async (email: string, token: string): Promise<boolean> => {
  if (typeof token !== 'string' || !token.trim()) {
    logger.error('Password reset email token is required');
    return false;
  }
  const resetLink = `${getNormalizedPublicClientUrl()}/reset-password?token=${encodeURIComponent(token)}`;

  return sendEmail({
    to: email,
    subject: 'Reset your RingRift password',
    text: `You requested a password reset. Click the following link to reset your password: ${resetLink}`,
    html: `
      <h1>Password Reset Request</h1>
      <p>You requested a password reset. Click the link below to reset your password:</p>
      <a href="${resetLink}">Reset Password</a>
      <p>If you didn't request this, you can safely ignore this email.</p>
      <p>This link will expire in 1 hour.</p>
    `,
  });
};
