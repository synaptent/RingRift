-- Store emails in canonical lowercase form. Refuse to run if two accounts
-- differ only by case/whitespace, since lowercasing would violate the unique
-- index on users.email. Resolve any clash by hand, then re-run.
DO $$
DECLARE
  clash_count integer;
BEGIN
  SELECT count(*) INTO clash_count
  FROM (
    SELECT lower(trim(email))
    FROM "users"
    GROUP BY 1
    HAVING count(*) > 1
  ) AS clashes;

  IF clash_count > 0 THEN
    RAISE EXCEPTION 'Cannot lowercase emails: % email address(es) are shared by accounts that differ only by case or surrounding whitespace', clash_count;
  END IF;
END
$$;

UPDATE "users"
SET "email" = lower(trim("email"))
WHERE "email" <> lower(trim("email"));
