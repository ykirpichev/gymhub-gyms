#!/bin/bash
# Builds /app as a git repository with a fixed history (fixed authors and dates, so fixed hashes).
set -euo pipefail
cd /app
git init -q -b main .
export GIT_AUTHOR_NAME="Rin Okafor" GIT_AUTHOR_EMAIL="rin@textkit.example"
export GIT_COMMITTER_NAME="Rin Okafor" GIT_COMMITTER_EMAIL="rin@textkit.example"
i=0
for step in /tmp/history/[0-9][0-9]; do
  i=$((i + 1))
  cp -r "$step/files/." /app/
  git add -A
  export GIT_AUTHOR_DATE="2026-10-$(printf %02d $((1 + i)))T10:00:00+00:00" GIT_COMMITTER_DATE="2026-10-$(printf %02d $((1 + i)))T10:00:00+00:00"
  git -c core.fileMode=false -c commit.gpgsign=false commit -q -F "$step/MESSAGE"
done
git log --oneline -3
