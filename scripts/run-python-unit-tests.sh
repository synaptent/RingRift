#!/usr/bin/env bash
# Run one part of the ai-service tests that no other required check runs.
#
# Usage: scripts/run-python-unit-tests.sh PART PARTS [BASE]   (for example: 1 14)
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
SLOW=tests/slow_files.txt
LOGS=$(mktemp -d)
echo "logs=$LOGS" >> "${GITHUB_OUTPUT:-/dev/null}"
export KNOWN LOGS

run_pytest() {
  ../scripts/run-isolated.sh timeout -k 5 300 python -m pytest -q -p no:cacheprovider "$@" < /dev/null
}
export -f run_pytest

# Code 5 also means that every test of the file was left out, which is fine.
finished() {
  local log=$1 status=$2
  [ "$status" = 0 ] || [ "$status" = 5 ] || return 1
  ../scripts/check-pytest-log.sh "$log"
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
  run_pytest -rfEs "$file" -m "not slow and not integration and not gpu and not mcts" \
    ${skip[@]+"${skip[@]}"} > "$log" 2>&1 || status=$?
  finished "$log" "$status"
}
export -f run_unlisted

# What pytest counted in one log, such as " (12 passed, 3 skipped)". Two runs can be
# compared by these, since a file that lost some of its tests still passes.
counts() {
  sed -nE 's/^([0-9]+ [a-z]+(, [0-9]+ [a-z ]+)*) in [0-9.]+s.*/\1/p' "$1" | tail -n 1 |
    sed -E 's/(, )?[0-9]+ warnings?//; s/.+/ (&)/'
}
export -f counts

run_file() {
  local file=$1 log="$LOGS/${1//\//__}" started=$SECONDS
  local -a skip=() recheck=()
  if run_unlisted "$file" "$log"; then
    echo "ok   $((SECONDS - started))s $file$(counts "$log")"
    echo "$file" >> "$LOGS/passed"
  else
    echo "FAIL $((SECONDS - started))s $file$(counts "$log")"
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

# contracts/ and the top-level files have their own jobs. Longest files first, each to the
# part with the least work so far, so that the parts end together. Every part works out the
# same split, in which each file that was found has one place.
find tests -mindepth 2 -name 'test_*.py' \
  -not -path 'tests/archive/*' -not -path 'tests/benchmarks/*' -not -path 'tests/contracts/*' |
  awk -v slow="$SLOW" '
    BEGIN { while ((getline line < slow) > 0) if (split(line, word) == 2) seconds[word[2]] = word[1] }
    { print ($0 in seconds ? seconds[$0] : 4), $0 }' | LC_ALL=C sort -k1,1nr -k2 |
  awk -v part="$part" -v parts="$parts" '{
    least = 1
    for (i = 2; i <= parts; i++) if (work[i] + 0 < work[least] + 0) least = i
    work[least] += $1
    if (least == part) print $2
  }' > "$LOGS/files"
echo "Part $part of $parts: $(wc -l < "$LOGS/files") files"
if [ ! -s "$LOGS/files" ]; then
  echo "::error::Part $part of $parts has no test files, so it would pass without testing anything."
  exit 1
fi
# What a file writes to its copy of the home folder is thrown away, so without this each
# one would compile the app code again. Code that does not compile fails its own tests.
python -m compileall -qq -j 0 . || true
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
