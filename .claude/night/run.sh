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
timeout --signal=TERM --kill-after=30m 8h claude -p "$(cat .claude/night/protocol.md)" \
  --permission-mode dontAsk --settings .claude/night/settings.json \
  --output-format stream-json --verbose < /dev/null > "tmp/night/$(date +%F).jsonl"
