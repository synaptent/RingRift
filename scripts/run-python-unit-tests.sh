#!/usr/bin/env bash
# Run one part of the ai-service tests that no other required check runs.
#
# Usage: scripts/run-python-unit-tests.sh PART PARTS   (for example: 1 5)
#
# Test files are found, not listed, so new ones are included automatically. Each
# file runs in its own process: one file's crash, hang or leftover global state
# cannot affect another. On GitHub each also gets an empty /tmp and a network with
# only loopback, because app code keeps shared state at fixed paths under /tmp.
# Tests in ai-service/tests/known_failures.txt are left out by name; the rest of
# their file still runs.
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
  # shellcheck disable=SC2016
  sudo -E env "PATH=$PATH" "HOME=$HOME" "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}" unshare --mount --net \
    sh -c 'mount -t tmpfs tmpfs /tmp && ip link set lo up &&
      exec setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups "$@"' sh "$@"
}
export -f isolated

run_file() {
  local file=$1 log="$LOGS/${1//\//__}" status=0 started=$SECONDS id
  local -a skip=()
  while read -r id _; do
    [ "$id" = "$file" ] && return # The whole file is listed.
    [[ $id == "$file::"* ]] && skip+=("--deselect=$id")
  done < "$KNOWN"
  isolated timeout -k 5 300 python -m pytest "$file" -q -p no:cacheprovider \
    -m "not slow and not integration and not gpu and not mcts" \
    ${skip[@]+"${skip[@]}"} > "$log" 2>&1 < /dev/null || status=$?
  # 5 means that every test in the file was left out by its marker or by name.
  if [ "$status" = 0 ] || [ "$status" = 5 ]; then
    echo "ok   $((SECONDS - started))s $file"
  else
    echo "FAIL $((SECONDS - started))s $file (exit $status)"
    mv "$log" "$log.failed"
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
