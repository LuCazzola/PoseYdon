#!/usr/bin/env bash
# One night of unattended work, started by a timer at 22:30. Each step is its own sandboxed agent in
# its own fresh checkout of `main`: triage, then one agent per chosen issue (two at a time), then the
# morning report. No issue starts after 03:30; whatever still runs is stopped at 06:00.
# Nothing runs while `.claude/night/STOP` exists (the owner's switch), while another run holds the
# lock, or when this checkout is not a clean, green `main`.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD" night="$PWD/tmp/night" work="$PWD/tmp/night/work" today="$(date +%F)"
mkdir -p "$night"
exec >> "$night/$today.log" 2>&1
exec 9> "$night/lock"
flock -n 9 || { echo "another night run holds the lock"; exit 1; }
[ ! -e .claude/night/STOP ] || { echo "STOP file present"; exit 0; }
# The run acts on GitHub with a token limited to this repository, never with the owner's login or SSH key.
[ ! -r "$HOME/.config/poseydon-night/env" ] || . "$HOME/.config/poseydon-night/env"
token="$HOME/.config/poseydon-night/token"
[ -r "$token" ] || { echo "no token at $token"; exit 1; }
GH_TOKEN="$(cat "$token")"
export GH_TOKEN GIT_SSH_COMMAND=false GIT_CONFIG_COUNT=3
export GIT_CONFIG_KEY_0="url.https://github.com/.insteadOf" GIT_CONFIG_VALUE_0="git@github.com:"
export GIT_CONFIG_KEY_1="credential.https://github.com.helper" GIT_CONFIG_VALUE_1=""
export GIT_CONFIG_KEY_2="credential.https://github.com.helper" GIT_CONFIG_VALUE_2="!gh auth git-credential"
[ "$(git branch --show-current)" = main ] && [ -z "$(git status --porcelain)" ] || { echo "the checkout is not a clean main"; exit 1; }
git pull --ff-only
for workflow in tests.yml docs.yml; do
  [ "$(gh run list --workflow "$workflow" --branch main --event push --limit 1 --json conclusion --jq '.[0].conclusion')" = success ] || { echo "main is not green: $workflow"; exit 1; }
done
url="https://github.com/$(gh repo view --json nameWithOwner --jq .nameWithOwner).git"
day="$([ "$(date +%H)" -ge 12 ] && echo tomorrow || echo today)"
last_start="$(date -d "$day 03:30" +%s)" stop="$(date -d "$day 06:00" +%s)"

# A fresh checkout of `main` named $1 under $work, on branch night/$1, with its environment synced.
checkout() {
  rm -rf "${work:?}/$1"
  git clone -q "$root" "$work/$1"
  git -C "$work/$1" remote set-url origin "$url"
  git -C "$work/$1" fetch -q origin main
  git -C "$work/$1" switch -q --no-track -C "night/$1" origin/main
  (cd "$work/$1" && mkdir -p third_party/fbxsdk && uv sync -q)
}

# One agent in checkout $1, for at most $2 seconds, on the rules, the step $3 and the closing line $4.
agent() {
  (cd "$work/$1" && timeout --signal=TERM --kill-after=2m "$2" \
    claude -p "$(cat "$root/.claude/night/rules.md" "$root/.claude/night/$3"; echo; echo "$4")" \
      --permission-mode dontAsk --settings "$root/.claude/night/settings.json" \
      --output-format stream-json --verbose < /dev/null > "$night/$today-$1-${3%.md}.jsonl") \
    || echo "$1 $3 ended with status $?"
}

mkdir -p "$work"
checkout coordinator
agent coordinator 3600 triage.md "Today is $today."
for issue in $(grep -xE '[0-9]+' "$work/coordinator/queue.txt" 2> /dev/null | head -10); do
  while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n || true; done
  [ "$(date +%s)" -lt "$last_start" ] && [ ! -e .claude/night/STOP ] || break
  limit=$(( stop - $(date +%s) )); [ "$limit" -le 7200 ] || limit=7200
  (checkout "$issue" \
    && agent "$issue" "$limit" worker.md "Your issue is #$issue. Your branch is night/$issue. Your deadline is $(date -d "@$(( $(date +%s) + limit - 600 ))" +%H:%M)."
   rm -rf "${work:?}/$issue") &
done
wait
agent coordinator 1800 report.md "Today is $today."
rm -rf "${work:?}"
