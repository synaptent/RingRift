#!/usr/bin/env bash
# Fail unless this output shows that pytest finished, and ran or left out at least one test.
#
# Usage: scripts/check-pytest-log.sh LOG
#
# pytest's exit code is not enough. Code under test can end the process with code 0
# or stop the run early. The reason is added to the log.
set -euo pipefail

log=$1
# The notice of pytest.exit() spans several lines when its message does.
if grep -qE '^!+ (.*Exit:|.* !+$)' "$log"; then
  echo "pytest stopped before the last test." >> "$log"
  exit 1
fi
if ! grep -qE '^(=+ )?[0-9]+ (passed|skipped|deselected|xfailed|xpassed)' "$log"; then
  echo "pytest did not report any test, or was ended before its summary." >> "$log"
  exit 1
fi
