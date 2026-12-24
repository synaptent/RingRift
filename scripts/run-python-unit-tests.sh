#!/usr/bin/env bash
# Run one part of the ai-service tests that no other required check runs.
#
# Usage: scripts/run-python-unit-tests.sh PART PARTS   (for example: 1 5)
#
# Test files are found, not listed, so new ones are included automatically. Each
# file runs in its own process: one file's crash, hang or leftover global state
# cannot affect another. On GitHub each also gets an empty /tmp, its own copy of the
# home folder with the checkout, and a network with only loopback, because app code
# keeps state at fixed paths. No test can pass or fail through another's files.
# Tests in ai-service/tests/known_failures.txt are left out by name; the rest of
# their file still runs. They run separately, and one that passes gives a warning.
# Four files run at once. One that fails runs again alone, since some tests allow
# only a fraction of a second: it must pass then, and that gives a warning too.
set -euo pipefail

part=$1 parts=$2
cd "$(dirname "$0")/../ai-service"
export PYTHONPATH=. RINGRIFT_FORCE_CPU=1 OMP_NUM_THREADS=1
KNOWN=tests/known_failures.txt
LOGS=$(mktemp -d)
export KNOWN LOGS

isolated() {
  if [ -z "${GITHUB_ACTIONS:-}" ]; then
    "$@"
    return
  fi
  # Making a namespace needs root; setpriv then goes back to the normal user.
  # The folders are on disk, since tests check for free space. This sudo has no -E.
  local -a environment
  local private
  mapfile -d '' environment < <(env -0)
  private=$(mktemp -d)
  mkdir "$private/tmp" "$private/home" "$private/work"
  # shellcheck disable=SC2016
  sudo env "${environment[@]}" "PRIVATE=$private" unshare --mount --net sh -c '
    mount -t overlay overlay \
      -o "lowerdir=$HOME,upperdir=$PRIVATE/home,workdir=$PRIVATE/work" "$HOME" &&
      mount --bind "$PRIVATE/tmp" /tmp && ip link set lo up && cd "$PWD" &&
      exec setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups "$@"' sh "$@"
}
export -f isolated

run_pytest() {
  isolated timeout -k 5 300 python -m pytest -q -p no:cacheprovider "$@" < /dev/null
}
export -f run_pytest

# Run one file without its listed tests, and set the caller's skip and recheck.
run_unlisted() {
  local file=$1 id note status=0
  while read -r id note; do
    [[ $id == "$file" || $id == "$file::"* ]] || continue
    [ "$note" = random ] || recheck+=("$id")
    [ "$id" != "$file" ] || return 0 # The whole file is listed.
    skip+=("--deselect=$id")
  done < "$KNOWN"
  run_pytest "$file" -m "not slow and not integration and not gpu and not mcts" \
    ${skip[@]+"${skip[@]}"} || status=$?
  # 5 means that every test in the file was left out by its marker or by name.
  [ "$status" = 0 ] || [ "$status" = 5 ]
}
export -f run_unlisted

run_file() {
  local file=$1 started=$SECONDS
  local -a skip=() recheck=()
  if run_unlisted "$file" > "$LOGS/${file//\//__}" 2>&1; then
    echo "ok   $((SECONDS - started))s $file"
  else
    echo "FAIL $((SECONDS - started))s $file"
    echo "$file" >> "$LOGS/failed"
  fi

  # Say so when a listed test starts to pass, so that the list shrinks.
  if [ ${#recheck[@]} -gt 0 ]; then
    { run_pytest -rp --tb=no "${recheck[@]}" 2>&1 || true; } | sed -n \
      's|^PASSED \(.*\)|::warning file=ai-service/tests/known_failures.txt::\1 passes now. Delete its line.|p'
  fi
}
export -f run_file

# contracts/ and the top-level files have their own jobs. Largest files first, so
# that a long one does not start last.
find tests -mindepth 2 -name 'test_*.py' \
  -not -path 'tests/archive/*' -not -path 'tests/benchmarks/*' -not -path 'tests/contracts/*' \
  -exec wc -c {} + | awk '$2 != "total"' | sort -k1,1nr -k2 |
  awk -v part="$part" -v parts="$parts" 'NR % parts == part % parts { print $2 }' > "$LOGS/files"
echo "Part $part of $parts: $(wc -l < "$LOGS/files") files"
if [ ! -s "$LOGS/files" ]; then
  echo "::error::Part $part of $parts has no test files, so it would pass without testing anything."
  exit 1
fi
xargs -P 4 -I{} bash -c 'run_file {}' < "$LOGS/files"

failed=0
touch "$LOGS/failed"
while read -r file; do
  skip=() recheck=()
  log="$LOGS/${file//\//__}"
  if run_unlisted "$file" > "$log.alone" 2>&1; then
    names=$(sed -n 's/^FAILED \([^ ]*\).*/\1/p' "$log" | paste -sd ' ' -)
    echo "::warning file=ai-service/$file::Failed beside other tests and passed alone, so it depends on timing: ${names:-$file}"
  else
    failed=$((failed + 1))
  fi
  for output in "$log" "$log.alone"; do
    echo "::group::$(basename "$output")"
    tail -n 200 "$output"
    echo '::endgroup::'
  done
done < "$LOGS/failed"
echo "$failed test files failed"
[ "$failed" = 0 ]
