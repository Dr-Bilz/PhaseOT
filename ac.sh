#!/bin/bash
set -euo pipefail

# Usage: ./ac.sh [username] [branch] [message]
# - username: defaults to "guest"
# - branch:   defaults to "main"
# - message:  optional commit message; defaults to "General"

username="${1:-guest}"
branch="${2:-main}"
message="${3:-General}"

timestamp="$(date +'%Y-%m-%d %H:%M:%S')"
commit_msg="[$username] $message | $timestamp"

# Show what will be committed (optional)
git status --short

# Add all changes except those ignored by .gitignore
git add .

# Commit changes only when there is something staged.
committed=false
if git diff --cached --quiet; then
  echo "No new changes to commit. Will try pushing existing local commits."
else
  git commit -m "$commit_msg"
  committed=true
fi

# Sync local branch with remote branch before push.
# This avoids "divergent branches" and non-fast-forward push errors
# without requiring any git config changes.
echo "Syncing with remote '$branch' via rebase..."
if ! git pull --rebase origin "$branch"; then
  echo "Error: Failed to rebase local '$branch' onto origin/$branch."
  echo "Resolve conflicts (if any), then re-run ./ac.sh."
  exit 1
fi

# Push changes to the specified/default branch.
if ! git push origin "$branch"; then
  echo "Error: Failed to push changes to '$branch' branch after rebase."
  exit 1
fi

if [ "$committed" = true ]; then
  echo "Changes committed and pushed successfully."
else
  echo "No commit created; pushed existing local commits successfully."
fi
echo "  user:    $username"
echo "  branch:  $branch"
echo "  message: $message"