#!/usr/bin/env bash
# One night of unattended work. A timer starts it at 22:30; it is told to stop at 06:30 and killed at 07:00.
# Nothing runs while `.claude/night/STOP` exists (the owner's switch), a run is in progress, or the checkout is not a clean `main`.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p tmp/night
log="tmp/night/$(date +%F).log"
exec >> "$log" 2>&1
exec 9> tmp/night/lock
flock -n 9 || { echo "another night run holds the lock"; exit 1; }
[ ! -e .claude/night/STOP ] || { echo "STOP file present"; exit 0; }
[ "$(git branch --show-current)" = main ] && [ -z "$(git status --porcelain)" ] || { echo "the checkout is not a clean main"; exit 1; }
git pull --ff-only
[ "$(gh run list --branch main --limit 2 --json conclusion --jq 'map(.conclusion) | unique | join(",")')" = success ] || { echo "main is not green"; exit 1; }
timeout --signal=TERM --kill-after=30m 8h claude -p "$(cat .claude/night/protocol.md)" \
  --permission-mode dontAsk --settings .claude/night/settings.json \
  --output-format stream-json --verbose < /dev/null > "tmp/night/$(date +%F).jsonl"
