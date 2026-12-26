#!/bin/bash
# Checks the Prometheus and Alertmanager files in monitoring/ with the official
# tools (promtool, amtool), which run in Docker. CI runs this script too.
#
# Exit codes:
#   0 - everything that was asked for was checked and is right
#   1 - a file is wrong
#   2 - a tool is missing, so something could not be checked

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 2

PROMETHEUS_DIR="monitoring/prometheus"
ALERTMANAGER_DIR="monitoring/alertmanager"
RULE_FILES=(alerts.yml alerting-rules.yaml staging-alerts.yml)
PROMETHEUS_IMAGE="prom/prometheus:latest"
ALERTMANAGER_IMAGE="prom/alertmanager:latest"

ERRORS=0
UNCHECKED=0
VERBOSE=false

show_help() {
    cat << EOF
Usage: ./scripts/validate-monitoring-configs.sh [OPTIONS]

Options:
    --yaml-only     Only check that the files are valid YAML (no Docker)
    --docker-only   Only run promtool and amtool (needs Docker)
    --verbose, -v   Show the output of every check
    --help, -h      Show this help

Without an option it runs both. If Docker isn't running, it says so and ends
with code 2, because then promtool and amtool have checked nothing.
EOF
}

# check DESCRIPTION COMMAND...
check() {
    local description="$1" output
    shift
    if output=$("$@" 2>&1); then
        echo "✓ $description"
        [[ "$VERBOSE" == true ]] && echo "$output"
    else
        echo "✗ $description"
        echo "$output"
        ERRORS=$((ERRORS + 1))
    fi
}

not_checked() {
    echo "⚠ Not checked: $1"
    UNCHECKED=$((UNCHECKED + 1))
}

check_yaml() {
    if ! python3 -c 'import yaml' 2> /dev/null; then
        not_checked "YAML (needs Python 3 with PyYAML)"
        return
    fi
    local file
    for file in "$PROMETHEUS_DIR"/*.y*ml "$ALERTMANAGER_DIR"/*.yml; do
        check "YAML: $file" python3 -c 'import sys, yaml; yaml.safe_load(open(sys.argv[1], encoding="utf-8"))' "$file"
    done
}

# The folder is mounted where the Docker setups put its files, so the paths in
# prometheus.yml are right without changing them.
promtool() {
    docker run --rm --entrypoint promtool -v "$PWD/$PROMETHEUS_DIR:/etc/prometheus:ro" "$PROMETHEUS_IMAGE" "$@"
}

amtool() {
    docker run --rm --entrypoint amtool -v "$PWD/$ALERTMANAGER_DIR:/etc/alertmanager:ro" "$ALERTMANAGER_IMAGE" "$@"
}

check_with_official_tools() {
    if ! docker info > /dev/null 2>&1; then
        not_checked "promtool and amtool (Docker isn't running)"
        return
    fi
    local file
    check "Prometheus settings" promtool check config /etc/prometheus/prometheus.yml
    for file in "${RULE_FILES[@]}"; do
        check "Alerts: $file" promtool check rules "/etc/prometheus/$file"
    done
    check "Test cases for alerts" promtool test rules /etc/prometheus/alerts.test.yml
    check "Alertmanager settings" amtool check-config /etc/alertmanager/alertmanager.yml
}

warn_about_secrets() {
    local found
    found=$(grep -rnE "(password|secret|token|key):[[:space:]]*['\"]?[a-zA-Z0-9]{16,}['\"]?" monitoring/ | grep -v '\${' | cut -d: -f1,2)
    if [[ -n "$found" ]]; then
        echo "⚠ These lines look like a password or key. Please check them:"
        echo "$found"
    fi
}

YAML=true
OFFICIAL=true
for argument in "$@"; do
    case "$argument" in
        --yaml-only) OFFICIAL=false ;;
        --docker-only) YAML=false ;;
        --verbose | -v) VERBOSE=true ;;
        --help | -h) show_help; exit 0 ;;
        *) echo "Unknown option: $argument"; show_help; exit 2 ;;
    esac
done
if [[ "$YAML" == false && "$OFFICIAL" == false ]]; then
    echo "--yaml-only and --docker-only together leave nothing to check"
    exit 2
fi

[[ "$YAML" == true ]] && check_yaml
[[ "$OFFICIAL" == true ]] && check_with_official_tools
warn_about_secrets

if [[ $ERRORS -gt 0 ]]; then
    echo "$ERRORS check(s) failed."
    exit 1
fi
if [[ $UNCHECKED -gt 0 ]]; then
    echo "Nothing wrong found, but not everything was checked."
    exit 2
fi
if [[ "$OFFICIAL" == false ]]; then
    echo "The files are valid YAML. promtool and amtool were not asked."
else
    echo "All checks passed."
fi
