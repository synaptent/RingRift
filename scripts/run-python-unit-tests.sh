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

run_file() {
  local file=$1 log="$LOGS/${1//\//__}" status=0 started=$SECONDS id note whole=
  local -a skip=() recheck=()
  while read -r id note; do
    [[ $id == "$file" || $id == "$file::"* ]] || continue
    [ "$id" = "$file" ] && whole=1 # The whole file is listed.
    skip+=("--deselect=$id")
    [ "$note" = random ] || recheck+=("$id")
  done < "$KNOWN"

  if [ -z "$whole" ]; then
    run_pytest "$file" -m "not slow and not integration and not gpu and not mcts" \
      ${skip[@]+"${skip[@]}"} > "$log" 2>&1 || status=$?
  fi
  # 5 means that every test in the file was left out by its marker or by name.
  if [ "$status" = 0 ] || [ "$status" = 5 ]; then
    echo "ok   $((SECONDS - started))s $file"
  else
    echo "FAIL $((SECONDS - started))s $file (exit $status)"
    mv "$log" "$log.failed"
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
xargs -P 4 -I{} bash -c 'run_file {}' < "$LOGS/files"

failed=0
for log in "$LOGS"/*.failed; do
  [ -e "$log" ] || continue
  failed=$((failed + 1))
  echo "::group::$(basename "$log" .failed)"
  tail -n 200 "$log"
  echo '::endgroup::'
done
echo "$failed test files failed"
[ "$failed" = 0 ]
