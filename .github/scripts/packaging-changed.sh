#!/bin/bash
# Set the step output "packaging" to whether the packaging jobs (Docker image,
# PyInstaller bundles) have to run: always, except on pull requests that change
# no packaging files. Needs EVENT_NAME and a checkout with the parent commit.
set -euo pipefail

if [ "$EVENT_NAME" != "pull_request" ]; then
  echo "packaging=true" >> "$GITHUB_OUTPUT"
  exit 0
fi
# The PR checkout is a merge commit; its first parent is the base.
changed=$(git diff --name-only HEAD^1 HEAD)
echo "$changed"
if grep -qE '^(Dockerfile|\.dockerignore|packaging/|pyproject\.toml|uv\.lock|Cargo\.(toml|lock)|\.cargo/|build_backend/|\.github/(workflows/build\.yml|scripts/))' <<< "$changed"; then
  echo "packaging=true" >> "$GITHUB_OUTPUT"
else
  echo "packaging=false" >> "$GITHUB_OUTPUT"
fi
