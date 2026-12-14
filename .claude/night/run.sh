#!/usr/bin/env bash
# One night of unattended work, started by a timer at 22:30. Each step is its own sandboxed agent in
# its own fresh checkout of `main`. A round is triage, then one agent per chosen issue (two at a time);
# rounds follow one another until 03:30 or until a round finds nothing to start, then the morning
# report. No issue starts after 03:30; whatever still runs is stopped at 06:00. When `main` is red,
# the night's only work is one agent that repairs it.
# Nothing runs while `.claude/night/STOP` exists (the owner's switch), while another run holds the
# lock, or when this checkout is not a clean `main`.
set -euo pipefail
cd "$(dirname "$0")/../.."
root="$PWD" night="$PWD/tmp/night" work="$PWD/tmp/night/work" today="$(date +%F)" run="$(date +%F-%H%M)"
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
# A check still running on `main` is waited for, twenty minutes at most, before `main` is judged.
latest() { gh run list --workflow "$1" --branch main --event push --limit 1 --json "$2" --jq ".[0].$2"; }
for _ in $(seq 40); do
  [ "$(latest tests.yml status)" != completed ] || [ "$(latest docs.yml status)" != completed ] || break
  sleep 30
done
green=yes
for workflow in tests.yml docs.yml; do
  [ "$(gh run list --workflow "$workflow" --branch main --event push --limit 1 --json conclusion --jq '.[0].conclusion')" = success ] || { echo "main is not green: $workflow"; green=no; }
done
url="https://github.com/$(gh repo view --json nameWithOwner --jq .nameWithOwner).git" owner="$(gh repo view --json owner --jq .owner.login)"
day="$([ "$(date +%H)" -ge 12 ] && echo tomorrow || echo today)"
last_start="$(date -d "$day 03:30" +%s)" stop="$(date -d "$day 06:00" +%s)"
[ "$(date +%s)" -lt "$last_start" ] || { echo "too late to start a night"; exit 0; }

# A fresh checkout of `main` named $1 under $work, on branch night/$1, with its environment synced.
checkout() {
  rm -rf "${work:?}/$1"
  git clone -q "$root" "$work/$1"
  git -C "$work/$1" remote set-url origin "$url"
  git -C "$work/$1" fetch -q origin main
  git -C "$work/$1" switch -q --no-track -C "night/$1" origin/main
  (cd "$work/$1" && mkdir -p third_party/fbxsdk && uv sync -q)
}

# Whether night/$1 is free to start on: no open pull request holds it. A branch left by a closed one is removed.
free() {
  [ "$(gh pr list --head "night/$1" --state open --json number --jq length)" = 0 ] || return 1
  git push -q "$url" --delete "night/$1" 2> /dev/null || true
}

# One agent in checkout $1, for at most $2 seconds, on the rules, the step $3 and the closing line $4.
# Every agent is Opus 5.5 at high effort: the owner's choice.
agent() {
  (cd "$work/$1" && timeout --signal=TERM --kill-after=2m "$2" \
    claude -p "$(cat "$root/.claude/night/rules.md" "$root/.claude/night/$3"; echo; echo "$4")" \
      --model claude-opus-5-5 --effort high \
      --permission-mode dontAsk --settings "$root/.claude/night/settings.json" \
      --output-format stream-json --verbose < /dev/null > "$night/$run-$round-$1-${3%.md}.jsonl" 9>&-) \
    || echo "$1 $3 ended with status $?"
}

# A worker's time: until 06:00, and two hours at most.
limit() { local left=$(( stop - $(date +%s) )); echo $(( left < 7200 ? left : 7200 )); }
deadline() { date -d "@$(( $(date +%s) + $(limit) - 600 ))" +%H:%M; }

mkdir -p "$work"
round=0 tried=" "
if [ "$green" = no ]; then
  if free repair; then
    checkout repair
    agent repair "$(limit)" repair.md "Your branch is night/repair. Your deadline is $(deadline)."
  else
    echo "a repair pull request is already open"
  fi
else
  while [ "$(date +%s)" -lt "$last_start" ] && [ ! -e .claude/night/STOP ]; do
    round=$(( round + 1 )) started=0
    checkout coordinator
    agent coordinator 3600 triage.md "Today is $today, round $round of the night. Already taken tonight, not to be queued again:${tried}"
    for issue in $(tr -d '\r' < "$work/coordinator/queue.txt" 2> /dev/null | grep -xE '[0-9]+' | awk '!seen[$0]++' | head -10); do
      while [ "$(jobs -rp | wc -l)" -ge 2 ]; do wait -n || true; done
      [ "$(date +%s)" -lt "$last_start" ] && [ ! -e .claude/night/STOP ] || break
      [ "${tried#* "$issue" }" = "$tried" ] || { echo "skipping #$issue: already taken tonight"; continue; }
      [ "$(gh issue view "$issue" --json author,state --jq '.author.login + " " + .state')" = "$owner OPEN" ] || { echo "skipping #$issue: not an open issue of the owner"; continue; }
      free "$issue" || { echo "skipping #$issue: it has an open pull request"; continue; }
      tried="$tried$issue " started=$(( started + 1 ))
      (checkout "$issue" \
        && agent "$issue" "$(limit)" worker.md "Your issue is #$issue. Your branch is night/$issue. Your deadline is $(deadline)."
       rm -rf "${work:?}/$issue") &
    done
    wait
    [ "$started" -gt 0 ] || { echo "round $round started nothing: the night's work is over"; break; }
  done
fi
round=report
checkout coordinator
agent coordinator 1800 report.md "Today is $today."
rm -rf "${work:?}"
