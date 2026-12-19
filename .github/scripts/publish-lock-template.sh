#!/usr/bin/env bash
# Publish a release's lock template beside its Scenario Editor on Pages.
#
#   publish-lock-template.sh VERSION
#
# The editor upgrades an exported package in the browser, where there is no
# uv to lock it with; it locks it from the template instead
# (authoring/package_lock.py): a package of the release, locked by uv, served
# at <site>/<VERSION>/editor/lock-template.json. The template pins the
# framework as a PyPI release, so it is made once the release is on PyPI --
# after the docs are deployed -- and committed into the docs' directory on
# gh-pages. (A later redeploy of that version's docs with mike drops it: run
# this again.) Needs uv, and git with push access to gh-pages.
set -euo pipefail

VERSION="${1:?usage: publish-lock-template.sh VERSION}"
work="$(mktemp -d)"
trap 'rm -rf "${work}"' EXIT
template="${work}/lock-template.json"

# PyPI can take a while to serve a release it has just accepted.
for attempt in 1 2 3 4 5 6; do
  if SCENARIO_EXPORT_FRAMEWORK_VERSION="${VERSION}" uvx --refresh \
      --from "autoware-carla-scenario==${VERSION}" \
      scenario-document lock-template -o "${template}"; then
    break
  fi
  if [ "${attempt}" = 6 ]; then
    echo "::error::no lock template could be made for ${VERSION}"
    exit 1
  fi
  sleep $((attempt * 30))
done

# Committed on top of gh-pages as it is now; a push that races a docs deploy
# is retried on the new tip (never forced).
pages="${work}/pages"
for attempt in 1 2 3 4 5; do
  rm -rf "${pages}"
  git fetch --quiet --depth=1 origin "+refs/heads/gh-pages:refs/remotes/origin/gh-pages"
  git worktree add --quiet --detach "${pages}" refs/remotes/origin/gh-pages
  if [ ! -d "${pages}/${VERSION}/editor" ]; then
    echo "::warning::${VERSION} has no Scenario Editor on Pages; nothing to publish beside"
    git worktree remove --force "${pages}"
    exit 0
  fi
  cp "${template}" "${pages}/${VERSION}/editor/lock-template.json"
  git -C "${pages}" add "${VERSION}/editor/lock-template.json"
  if git -C "${pages}" diff --cached --quiet; then
    echo "${VERSION}'s lock template is already published"
    git worktree remove --force "${pages}"
    exit 0
  fi
  git -C "${pages}" commit --quiet -m "Publish ${VERSION}'s lock template"
  if git -C "${pages}" push --quiet origin HEAD:refs/heads/gh-pages; then
    echo "Published ${VERSION}/editor/lock-template.json"
    git worktree remove --force "${pages}"
    exit 0
  fi
  git worktree remove --force "${pages}"
  sleep $((attempt * 10))
done
echo "::error::could not push ${VERSION}'s lock template to gh-pages"
exit 1
