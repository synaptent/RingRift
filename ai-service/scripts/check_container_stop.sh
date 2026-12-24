#!/usr/bin/env bash
# Stop the AI service container the way a release does, while it computes a move.
# Usage: check_container_stop.sh IMAGE
set -euo pipefail

image=$1
work=$(mktemp -d)
name="ai-stop-check-$$"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true; rm -rf "$work"' EXIT

# Level 10 needs no network file here and thinks for about 16 seconds.
docker run --rm -e PYTHONPATH=/app "$image" python -c '
import json
from app.models import BoardType
from app.training.initial_state import create_initial_state
state = create_initial_state(board_type=BoardType.HEX8, num_players=3)
print(json.dumps({"game_state": state.model_dump(mode="json", by_alias=True), "player_number": 1, "difficulty": 10, "seed": 1}))
' | tail -1 > "$work/move.json"

docker run -d --name "$name" -p 127.0.0.1::8001 -e RINGRIFT_FORCE_CPU=1 "$image" >/dev/null
url="http://$(docker port "$name" 8001/tcp)"
for _ in $(seq 60); do
  curl -sf -o /dev/null "$url/health" && break
  sleep 1
done
echo "Main process: $(docker exec "$name" cat /proc/1/cmdline | tr '\0' ' ')"

curl -s -o "$work/reply.json" -w '%{http_code}' -H 'Content-Type: application/json' \
  --data @"$work/move.json" "$url/ai/move" > "$work/status" &
request=$!
sleep 2

start=$(date +%s)
docker stop "$name" >/dev/null
seconds=$(($(date +%s) - start))
code=$(docker inspect -f '{{.State.ExitCode}}' "$name")
wait "$request" || true

docker logs --tail 25 "$name" 2>&1
echo "Stopped after ${seconds}s with exit code $code."
echo "The move in progress got status $(cat "$work/status"): $(head -c 300 "$work/reply.json" 2>/dev/null || true)"

if [ "$code" = 137 ]; then
  echo "Docker had to kill the AI service." >&2
  exit 1
fi
if [ "$(cat "$work/status")" != 503 ]; then
  echo "The move in progress was cut off without an answer." >&2
  exit 1
fi
