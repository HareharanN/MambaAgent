#!/usr/bin/env bash
# Clone the repair-task repositories at pinned tags, build the sandbox image,
# and record the exact commits used.
#
#   bash eval/repofix/setup.sh ~/repofix-repos
#
# Writes repos.list next to the clones, which mambaagent-repofix reads with
# --repos-file. A repository whose suite does not pass on checkout is reported
# here and skipped by the task builder, so a stale pin degrades visibly rather
# than silently corrupting results.
set -euo pipefail

DEST="${1:-$HOME/repofix-repos}"
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$DEST"

# Trim with parameter expansion. Do not pipe through xargs: it applies quote
# processing, and an apostrophe anywhere in this file would abort the script.
trim() {
  local s="$1"
  s="${s#"${s%%[![:space:]]*}"}"
  printf '%s' "${s%"${s##*[![:space:]]}"}"
}

: > "$DEST/manifest.txt"
: > "$DEST/repos.list"
echo "cloning into $DEST"

while IFS='|' read -r name url ref cmd || [ -n "$name" ]; do
  name=$(trim "${name-}"); url=$(trim "${url-}")
  ref=$(trim "${ref-}");   cmd=$(trim "${cmd-}")
  case "$name" in ''|'#'*) continue ;; esac
  [ -n "$url" ] && [ -n "$ref" ] || { echo "  ! $name: malformed line - skipped"; continue; }

  if [ ! -d "$DEST/$name/.git" ]; then
    if ! git clone --quiet --depth 1 --branch "$ref" "$url" "$DEST/$name" 2>/dev/null; then
      echo "  ! $name: tag $ref not found upstream - skipped"
      continue
    fi
  fi
  sha=$(git -C "$DEST/$name" rev-parse HEAD)
  printf '%-15s %-9s %s\n' "$name" "$ref" "$sha" | tee -a "$DEST/manifest.txt"
  printf '%s=%s::%s\n' "$name" "$DEST/$name" "$cmd" >> "$DEST/repos.list"
done < "$HERE/repos.txt"

count=$(grep -c . "$DEST/repos.list" || true)
echo "$count repositories ready"

echo
if ! command -v docker >/dev/null 2>&1; then
  echo "! docker not found - it is needed to build tasks as well as to run them"
elif docker build -q -t mambaagent-repofix:latest "$HERE" >/dev/null 2>&1; then
  echo "built mambaagent-repofix:latest"
else
  echo "! docker build failed; run it by hand:  docker build -t mambaagent-repofix:latest $HERE"
fi

cat <<NEXT

Generate the task set (no GPU needed; every mutation is validated by running
the repository's own suite, so this takes a while):

  mambaagent-repofix --build --tasks $DEST/tasks.jsonl \\
    --repos-file $DEST/repos.list \\
    --per-repo 8 --candidates 60 --per-file 12 --issue summary
NEXT
