#!/usr/bin/env bash
# Copyright © 2026 Zhejiang Runhe Cloud Intelligence Technology Co., Ltd
# Only the builder decides whether tests may reuse a target-branch image.
set -euo pipefail

backend=${1:?Expected a Sail backend}
dockerfile="docker/sail/Dockerfile.sail_main.${backend}"
if [[ ! -f "$dockerfile" ]]; then
    echo "decision=absent" >> "$GITHUB_OUTPUT"
    exit 0
fi

# Use the full Git diff, including both sides of renames. GitHub's event
# path filters and compare API can omit image inputs after the first 300 files.
inputs=(
    "$dockerfile" "$dockerfile.dockerignore" .dockerignore
    ".github/workflows/docker-build-sail-${backend}.yml"
    .github/scripts/sail_image_inputs.sh
    verl examples scripts pyproject.toml setup.py README.md LICENSE Notice.txt uv.lock
)

# Top-level directory entries identify their entire subtrees, even in a shallow checkout.
fingerprint=$(git -c safe.directory="$PWD" ls-tree -z HEAD -- "${inputs[@]}" | sha256sum)
echo "fingerprint=${fingerprint%% *}" >> "$GITHUB_OUTPUT"
if [[ "${2:-}" == --fingerprint-only ]]; then
    exit 0
fi

# Always build on dispatch, new branches, and unavailable force-push bases.
range=""
case "$GITHUB_EVENT_NAME" in
    pull_request) range="${BASE_SHA:?}...${HEAD_SHA:?}" ;;
    push)
        if [[ -n "${BEFORE_SHA:-}" && ! "$BEFORE_SHA" =~ ^0+$ ]]; then
            range="${BEFORE_SHA}..${GITHUB_SHA:?}"
        fi
        ;;
esac

decision=build
if [[ -n "$range" ]] && git diff --quiet --no-renames "$range" -- "${inputs[@]}"; then
    decision=reuse
fi
echo "Sail ${backend} image decision: ${decision}"
echo "decision=${decision}" >> "$GITHUB_OUTPUT"
