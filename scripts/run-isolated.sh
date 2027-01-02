#!/usr/bin/env bash
# Run a command so that it shares no files or ports with the commands beside it.
#
# Usage: scripts/run-isolated.sh COMMAND [ARGUMENT...]
#
# App code keeps state at fixed paths. On GitHub the command therefore gets an empty
# /tmp, its own copy of the home folder with the checkout, and a network with only
# loopback. What it writes there is thrown away, so keep its output through a pipe or
# a redirect. The installed Python packages are outside these folders. Commands share
# them and the compiled copies that Python adds, which depend only on the package source.
# Anywhere else the command runs as it is.
set -euo pipefail

if [ -z "${GITHUB_ACTIONS:-}" ]; then
  exec "$@"
fi
# Making a namespace needs root; setpriv then goes back to the normal user.
# The folders are on disk, since tests check for free space. This sudo has no -E.
mapfile -d '' environment < <(env -0)
private=$(mktemp -d)
mkdir "$private/tmp" "$private/home" "$private/work"
# shellcheck disable=SC2016
exec sudo env "${environment[@]}" "PRIVATE=$private" unshare --mount --net sh -c '
  mount -t overlay overlay \
    -o "lowerdir=$HOME,upperdir=$PRIVATE/home,workdir=$PRIVATE/work" "$HOME" &&
    mount --bind "$PRIVATE/tmp" /tmp && ip link set lo up && cd "$PWD" &&
    exec setpriv --reuid="$SUDO_UID" --regid="$SUDO_GID" --init-groups "$@"' sh "$@"
