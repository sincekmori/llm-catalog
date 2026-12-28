#!/usr/bin/env bash
# Merges a pull request that nobody has read, if it changes nothing but the
# files named and CI passed for it.
#
#   merge-if-only.sh <pr> <file>...
#
# GH_TOKEN reads the pull request and the CI run (it needs `actions: read`).
# MERGE_TOKEN merges, and has to be a GitHub App's token: GitHub starts no
# workflow for what GITHUB_TOKEN does, so a merge by it would be followed by
# neither CI nor a release.
#
# A pull request that changes any other file is left open for a maintainer.
# One whose CI does not pass is left open too, and fails this script.
set -euo pipefail

pr="$1"
shift

# One read gives the head as it is now and the files it changes. Only this
# commit is merged, whatever is pushed later.
view="$(gh pr view "$pr" --json headRefOid,files --jq '.headRefOid, .files[].path')"
sha="$(sed -n 1p <<<"$view")"

unexpected="$(sed 1d <<<"$view" | grep -vxF -f <(printf '%s\n' "$@") || true)"
if [ -n "$unexpected" ]; then
	echo "Pull request $pr also changes these files, so it is left for a maintainer:"
	echo "$unexpected"
	exit 0
fi

# "CI passed" is the conclusion of the CI workflow's run for that commit, with
# every job in it. The run is created a moment after the push.
run=""
for _ in $(seq 1 30); do
	run="$(gh run list --workflow ci.yml --commit "$sha" --json databaseId --jq '.[0].databaseId // empty')"
	if [ -n "$run" ]; then
		break
	fi
	sleep 10
done
if [ -z "$run" ]; then
	echo "::error::No CI run showed up for pull request $pr at $sha."
	exit 1
fi

gh run watch "$run" --interval 15
conclusion="$(gh run view "$run" --json conclusion --jq .conclusion)"
if [ "$conclusion" != success ]; then
	echo "::error::CI did not pass for pull request $pr at $sha: its run $run ended as \"$conclusion\"."
	exit 1
fi

GH_TOKEN="$MERGE_TOKEN" gh pr merge "$pr" --merge --match-head-commit "$sha"
echo "Merged pull request $pr at $sha."
