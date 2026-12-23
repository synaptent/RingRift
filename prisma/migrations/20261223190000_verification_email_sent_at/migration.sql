-- When the confirmation email was handed to the email provider. NULL means it
-- never was (all accounts made before email worked), and such accounts are not
-- removed by the clean-up of unverified accounts.
ALTER TABLE "users" ADD COLUMN "verificationEmailSentAt" TIMESTAMP(3);
