#!/usr/bin/env bash
# Publishes the documentation to the gh-pages branch with mike, and prunes the
# release versions that no longer fit on GitHub Pages.
#
#   publish-docs.sh dev                  master's docs as `dev`; the site's
#                                        default while no release is `latest`
#   publish-docs.sh latest <version>     a release, which `latest` moves to
#   publish-docs.sh older <version>      an older release; `latest` stays
#
# Every mode also keeps the Scenario Editor's own page, <site>/editor/: an
# address without a version, which READMEs of scenario packages link to. It
# forwards to <site>/latest/editor/ (dev/ while no release is `latest`), query
# and all (`?package=...` opens a package).
#
# Why prune: every release used to stay on gh-pages for good, about 24 MB
# each. At about 490 versions the branch held 11 GB, and the Pages deployment
# refused it ("Artifact could not be deployed ... total size is less than
# 10GB"; Pages sites are limited to 1 GB). Only `dev` and the newest
# KEEP_RELEASES releases stay online, as well as whatever version holds an
# alias; every release keeps its full documentation as the .zip and .pdf
# assets of its GitHub Release.
#
# An older release that would not be among the newest KEEP_RELEASES once
# published is not deployed at all: its docs would be pruned again in the same
# push, leaving a green job and no docs online (#2795). The check keeps a
# version out only when it is already outside the newest KEEP_RELEASES; one
# admitted as the oldest kept is pruned by a later release, as any release
# is. The script checks that before deploying, and by default fails with an
# ::error:: that points at the release's .zip and .pdf assets instead;
# TOO_OLD=skip makes it a ::warning:: and a success, for the Release workflow,
# whose run finishing an older release must still go on to publish it to PyPI.
# A version that holds an alias is never pruned, so it is always deployed.
#
# Why retry: the Docs and Release workflows both run on a merge to master and
# both push to gh-pages, so one push can be rejected as non-fast-forward. A
# rejected attempt starts over from the new gh-pages tip.
#
# Environment:
#   CONFIG          the mkdocs config (default autoware_carla_scenario/mkdocs.yml)
#   KEEP_RELEASES   how many releases stay online (default 20)
#   TOO_OLD         `older` only: what to do with a version that would be
#                   pruned at once -- `fail` (default) or `skip`
set -euo pipefail

MODE="${1:?usage: publish-docs.sh dev|latest|older [version]}"
VERSION="${2:-}"
CONFIG="${CONFIG:-autoware_carla_scenario/mkdocs.yml}"
KEEP_RELEASES="${KEEP_RELEASES:-20}"
TOO_OLD="${TOO_OLD:-fail}"
ATTEMPTS=5

case "${MODE}" in
  dev) ;;
  latest | older)
    if ! [[ "${VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
      echo "::error::'${VERSION}' is not a version like 3.1.2"
      exit 1
    fi
    ;;
  *)
    echo "::error::unknown mode '${MODE}' (dev, latest or older)"
    exit 1
    ;;
esac
if ! [[ "${KEEP_RELEASES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "::error::KEEP_RELEASES must be a positive number, not '${KEEP_RELEASES}'"
  exit 1
fi
if [ "${TOO_OLD}" != "fail" ] && [ "${TOO_OLD}" != "skip" ]; then
  echo "::error::TOO_OLD must be 'fail' or 'skip', not '${TOO_OLD}'"
  exit 1
fi

mike() { uv run mike "$@" --config-file "${CONFIG}"; }

# Makes the local gh-pages the remote one, dropping a rejected attempt.
sync_gh_pages() {
  if git fetch --quiet --depth=1 origin \
      "+refs/heads/gh-pages:refs/remotes/origin/gh-pages" 2>/dev/null; then
    git update-ref refs/heads/gh-pages refs/remotes/origin/gh-pages
  fi
}

publish() {
  case "${MODE}" in
    latest)
      mike deploy --update-aliases "${VERSION}" latest
      mike set-default latest
      ;;
    older)
      mike deploy "${VERSION}"
      ;;
    dev)
      mike deploy --title "dev (master)" dev
      # Point the site root at dev only while there is no release to point at.
      if ! mike list --json | jq -e 'any(.[]; .aliases | index("latest"))' >/dev/null; then
        mike set-default dev
      fi
      ;;
  esac
}

# The releases prune() may delete: those that hold no alias, shaped X.Y.Z,
# read from `mike list --json` on stdin.
unaliased_releases() {
  jq -r '.[] | select((.aliases | length) == 0) | .version
                 | select(test("^[0-9]+\\.[0-9]+\\.[0-9]+$"))'
}

# In `older` mode, stops before deploying a version prune() would delete again
# in the same attempt: one that holds no alias and would not be among the
# newest KEEP_RELEASES releases. Fails (TOO_OLD=fail) or exits 0 without
# deploying (TOO_OLD=skip), pointing at the release's assets either way.
check_kept() {
  [ "${MODE}" = "older" ] || return 0
  # Each step is an assignment of its own, so a failing `mike list` or jq
  # aborts the script (set -e) rather than letting the check pass.
  local listing releases rank
  listing=$(mike list --json)
  if jq -e --arg v "${VERSION}" \
      'any(.[]; .version == $v and (.aliases | length) > 0)' \
      <<<"${listing}" >/dev/null; then
    return 0
  fi
  releases=$(unaliased_releases <<<"${listing}")
  releases=$(printf '%s\n%s\n' "${releases}" "${VERSION}" | sed '/^$/d' | sort -V -r -u)
  rank=$(echo "${releases}" | grep -n -x -F "${VERSION}" | cut -d: -f1)
  if [ "${rank}" -le "${KEEP_RELEASES}" ]; then
    return 0
  fi
  local release="the v${VERSION} GitHub Release"
  if [ -n "${GITHUB_REPOSITORY:-}" ]; then
    release="${GITHUB_SERVER_URL:-https://github.com}/${GITHUB_REPOSITORY}/releases/tag/v${VERSION}"
  fi
  local oldest
  oldest=$(echo "${releases}" | sed -n "${KEEP_RELEASES}p")
  local message="${VERSION} is not deployed: GitHub Pages keeps the newest ${KEEP_RELEASES} releases only (the oldest is ${oldest}), so its docs would be pruned again right away. Its full documentation is the .zip and .pdf assets of ${release}."
  if [ "${TOO_OLD}" = "skip" ]; then
    echo "::warning::${message}"
    exit 0
  fi
  echo "::error::${message} Raise KEEP_RELEASES to publish it anyway."
  exit 1
}

# Commits editor/index.html, the page that forwards to the newest editor, to
# the local gh-pages (with plumbing: gh-pages is not checked out) unless it is
# there already. The editor itself cannot be there: it finds the other
# versions' files next to its own (<site>/<version>/editor/).
publish_editor_page() {
  local target=dev blob index tree commit
  if mike list --json | jq -e 'any(.[]; .aliases | index("latest"))' >/dev/null; then
    target=latest
  fi
  blob=$(git hash-object -w --stdin <<HTML
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Scenario Editor</title>
<script>
  location.replace("../${target}/editor/" + location.search + location.hash);
</script>
<noscript><meta http-equiv="refresh" content="0; url=../${target}/editor/"></noscript>
</head>
<body><a href="../${target}/editor/">Open the Scenario Editor</a></body>
</html>
HTML
  )
  index=$(mktemp -d)
  GIT_INDEX_FILE="${index}/index" git read-tree gh-pages
  GIT_INDEX_FILE="${index}/index" git update-index --add \
    --cacheinfo "100644,${blob},editor/index.html"
  tree=$(GIT_INDEX_FILE="${index}/index" git write-tree)
  rm -rf "${index}"
  if [ "${tree}" = "$(git rev-parse 'gh-pages^{tree}')" ]; then
    return 0
  fi
  commit=$(git commit-tree "${tree}" -p gh-pages \
    -m "Forward editor/ to the ${target} Scenario Editor")
  git update-ref refs/heads/gh-pages "${commit}"
}

# Deletes the releases older than the newest KEEP_RELEASES. A version that
# holds an alias (`latest`) and anything not shaped X.Y.Z (`dev`) is kept.
prune() {
  local listing stale
  listing=$(mike list --json)
  stale=$(unaliased_releases <<<"${listing}" \
    | sort -V -r \
    | tail -n "+$((KEEP_RELEASES + 1))")
  if [ -z "${stale}" ]; then
    echo "No release docs to prune (keeping the newest ${KEEP_RELEASES})."
    return
  fi
  echo "Pruning $(echo "${stale}" | wc -l) release docs older than the newest ${KEEP_RELEASES}:"
  echo "${stale}" | tr '\n' ' '
  echo
  # shellcheck disable=SC2086 # one version per word
  mike delete -m "Prune docs older than the newest ${KEEP_RELEASES} releases" ${stale}
}

for attempt in $(seq 1 "${ATTEMPTS}"); do
  sync_gh_pages
  # Checked against each attempt's gh-pages tip, which a racing run may have
  # given newer releases.
  check_kept
  publish
  prune
  publish_editor_page
  if git push origin gh-pages; then
    exit 0
  fi
  echo "::warning::gh-pages moved during attempt ${attempt}; retrying from its new tip"
  sleep $((attempt * 10))
done
echo "::error::could not push gh-pages after ${ATTEMPTS} attempts"
exit 1
