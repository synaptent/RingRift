#!/usr/bin/env bash
# Source from a smoke script after changing to the repository root.
set -euo pipefail
unset DATABASE_URL PGHOSTADDR PGSERVICE PGSERVICEFILE PGOPTIONS PGPASSWORD PGPASSFILE
root="$(mktemp -d /tmp/rr-mail.XXXXXXXX)"
export PGHOST="$root" PGDATABASE=postgres PGPORT=5432 PGUSER=rr_migration
cleanup() {
  if [[ -f "$root/data/postmaster.pid" ]]; then
    pg_ctl -D "$root/data" -m fast -w stop >/dev/null || return 1
  fi
  rm -rf -- "$root"
}
trap cleanup EXIT
initdb --no-locale -E UTF8 -U "$PGUSER" -A trust -D "$root/data" >/dev/null
pg_ctl -D "$root/data" -l "$root/postgres.log" -o "-k $root -h '' -p $PGPORT" -w start >/dev/null
db() { psql -X -qAt -v ON_ERROR_STOP=1 -h "$root" -p "$PGPORT" -U "$PGUSER" -d "$PGDATABASE" "$@"; }
export NODE_ENV=test REDIS_URL='' DATABASE_URL="postgresql://$PGUSER@localhost/$PGDATABASE?host=$root&port=$PGPORT"
export JWT_SECRET="$(openssl rand -hex 32)" JWT_REFRESH_SECRET="$(openssl rand -hex 32)"
