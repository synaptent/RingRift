#!/usr/bin/env bash
# Run one part of the ai-service tests that no other required check runs.
#
# Usage: scripts/run-python-unit-tests.sh PART PARTS [BASE]   (for example: 1 5)
#
# With a BASE commit, part 1 also warns about each line that known_failures.txt has
# gained since then, so that no one can excuse a test without the job saying so.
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
# A file passes only if pytest finished it and ran or left out at least one test.
set -euo pipefail

part=$1 parts=$2 base=${3:-}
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
  # The folders are on disk, since tests check for free space. Nobody needs them after
  # the run, so "volatile" answers at once when a program asks to wait until the disk
  # has stored its data. SQLite asks that at every commit. This sudo has no -E.
  local -a environment
  local private
  mapfile -d '' environment < <(env -0)
  private=$(mktemp -d)
  mkdir "$private"/{empty,tmp,tmp-work,home,home-work}
  # shellcheck disable=SC2016
  sudo env "${environment[@]}" "PRIVATE=$private" unshare --mount --net sh -c '
    mount -t overlay overlay \
      -o "lowerdir=$HOME,upperdir=$PRIVATE/home,workdir=$PRIVATE/home-work,volatile" "$HOME" &&
      mount -t overlay overlay \
      -o "lowerdir=$PRIVATE/empty,upperdir=$PRIVATE/tmp,workdir=$PRIVATE/tmp-work,volatile" /tmp &&
      ip link set lo up && cd "$PWD" &&
      exec setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups "$@"' sh "$@"
}
export -f isolated

run_pytest() {
  isolated timeout -k 5 300 python -m pytest -q -p no:cacheprovider "$@" < /dev/null
}
export -f run_pytest

# pytest's own code is not enough. Code under test can end the process with code 0
# or stop the run early, and code 5 also means that the file has no tests at all.
finished() {
  local log=$1 status=$2
  if [ "$status" != 0 ] && [ "$status" != 5 ]; then
    return 1
  fi
  # The notice of pytest.exit() spans several lines when its message does.
  if grep -qE '^!+ (.*Exit:|.* !+$)' "$log"; then
    echo "pytest stopped before the last test." >> "$log"
    return 1
  fi
  if ! grep -qE '^[0-9]+ (passed|skipped|deselected|xfailed|xpassed)' "$log"; then
    echo "pytest did not report any test, or was ended before its summary." >> "$log"
    return 1
  fi
}
export -f finished

# Run one file without its listed tests, write its output to a log, and set the
# caller's skip and recheck.
run_unlisted() {
  local file=$1 log=$2 id note status=0
  while read -r id note; do
    [[ $id == "$file" || $id == "$file::"* ]] || continue
    [ "$note" = random ] || recheck+=("$id")
    [ "$id" != "$file" ] || return 0 # The whole file is listed.
    skip+=("--deselect=$id")
  done < "$KNOWN"
  run_pytest "$file" -m "not slow and not integration and not gpu and not mcts" \
    ${skip[@]+"${skip[@]}"} > "$log" 2>&1 || status=$?
  finished "$log" "$status"
}
export -f run_unlisted

run_file() {
  local file=$1 started=$SECONDS
  local -a skip=() recheck=()
  if run_unlisted "$file" "$LOGS/${file//\//__}"; then
    echo "ok   $((SECONDS - started))s $file"
    echo "$file" >> "$LOGS/passed"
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

if [ "$part" = 1 ] && [ -n "$base" ]; then
  git rev-parse --quiet --verify "$base^{commit}" > /dev/null || {
    echo "::error::Cannot compare the known failures: there is no commit $base."
    exit 1
  }
  entries() { sed -e '/^#/d' -e '/^[[:space:]]*$/d' | sort; }
  # The list may be missing in the base commit; then every line is new.
  git show "$base:./$KNOWN" 2> /dev/null | entries > "$LOGS/known-before" || true
  added=$(entries < "$KNOWN" | comm -13 "$LOGS/known-before" - | sed 's/%/%25/g' | awk '{ printf "%%0A%s", $0 }')
  if [ -n "$added" ]; then
    # One warning for all of them, since GitHub shows only the first ten of a step.
    echo "::warning file=ai-service/$KNOWN::This change stops requiring these tests to pass:$added"
  fi
fi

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
touch "$LOGS/passed" "$LOGS/failed"
xargs -P 4 -I{} bash -c 'run_file {}' < "$LOGS/files"

if ! missing=$(diff <(sort "$LOGS/files") <(sort "$LOGS/passed" "$LOGS/failed")); then
  echo "::error::Some test files have no result, or more than one."
  echo "$missing"
  exit 1
fi

failed=0
while read -r file; do
  skip=() recheck=()
  log="$LOGS/${file//\//__}"
  if run_unlisted "$file" "$log.alone"; then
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
