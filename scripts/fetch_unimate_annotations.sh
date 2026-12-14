#!/usr/bin/env bash
# Fetch UniMate's published inputs into data/_raw/UniML3D/ (gitignored), each pinned to a commit
# so the files never change under the recipe:
#
#   truebones_annotations/   Linzhan/Truebones-ZOO-Annotations: clips.csv (the Truebones clip
#                            index UniMate exports from) and scripts/probes/*.py (FBX repairs)
#   export/<dataset>/        Linzhan/UniML3D, annotations only (*.json, *.txt) for truebones and
#                            objaverse: skip lists, trims, facing pairs, joint names, frame counts
#
# Neither holds motion: Truebones files come from your own purchased copy, Objaverse GLBs from
# Linzhan/Objaverse-XL-Rigged-Animated. Also links data/_raw/unimate -> truebones.
#
#   scripts/fetch_unimate_annotations.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$ROOT/data/_raw/UniML3D"
hf() { uvx --from huggingface_hub hf download --repo-type dataset --quiet "$@" >/dev/null; }

hf Linzhan/Truebones-ZOO-Annotations --revision b127ca411ab15e9e3900a92d87f24778db1787a6 \
  --local-dir "$DEST/truebones_annotations" --include clips.csv --include "scripts/probes/*.py"
hf Linzhan/UniML3D --revision d0f19d943038fb782a26c2a615bd9b3d4f3a8728 --local-dir "$DEST" \
  --include "export/truebones/*.json" --include "export/truebones/*.txt" \
  --include "export/objaverse/*.json" --include "export/objaverse/*.txt"
rm -rf "$DEST/.cache" "$DEST/truebones_annotations/.cache"
echo "fetched: $DEST"

ln -sfn truebones "$ROOT/data/_raw/unimate"
echo "linked: $ROOT/data/_raw/unimate -> truebones"
