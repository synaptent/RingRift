-- Existing pending offers have no recorded replies. The requester already consents.
ALTER TABLE "rematch_requests"
    ADD COLUMN "acceptedSeats" INTEGER[] NOT NULL DEFAULT ARRAY[]::INTEGER[];
