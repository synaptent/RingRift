-- Two usernames may no longer differ only in capital letters. Existing accounts
-- keep their names: where several already share one, the oldest is covered by the
-- index and the others are left out of it by id, so this never fails on old data.
DO $$
DECLARE
  left_out text;
BEGIN
  LOCK TABLE "users" IN SHARE MODE;

  SELECT string_agg(quote_literal("id"), ', ') INTO left_out
  FROM (
    SELECT "id", row_number() OVER (PARTITION BY lower("username") ORDER BY "createdAt", "id") AS place
    FROM "users"
  ) AS same_name
  WHERE place > 1;

  EXECUTE 'CREATE UNIQUE INDEX "users_username_ignoring_case_key" ON "users" (lower("username"))'
    || coalesce(' WHERE "id" NOT IN (' || left_out || ')', '');
END
$$;
