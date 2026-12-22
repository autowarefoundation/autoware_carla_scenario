#!/usr/bin/env bash
# Print a digest of uv.lock that changes only when the dependencies do.
#
#   uv-lock-digest.sh [LOCKFILE]
#
# The key of the uv caches in CI (setup-env's action and stl-driver.yml's
# 'test' job), passed to setup-uv as part of its 'cache-suffix'. uv.lock
# records the version of each of the workspace's own members
# (autoware-carla-scenario and stl-driver), which release.yml bumps on every
# merge; hashing the raw lock gave a new key with every merge, so pull
# requests hardly ever found master's cache. The digest is of the lock without
# the 'version =' line of any package whose source is the workspace itself
# ('source = { editable = ... }' or '{ virtual = ... }'): a rule rather than a
# list of names, so a new member needs no change here. uv writes 'source'
# after 'version', so a 'version =' line is held until the next line shows
# whose it is.
set -euo pipefail

awk '
  /^version = / { held = $0; next }
  held != "" {
    if ($0 !~ /^source = \{ (editable|virtual) = /) print held
    held = ""
  }
  { print }
  END { if (held != "") print held }
' "${1:-uv.lock}" | sha256sum | cut -c1-16
