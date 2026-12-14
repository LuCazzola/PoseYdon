#!/usr/bin/env bash
# Fetch the two outside tools into third_party/ (gitignored):
#
#   third_party/blender/   Blender 4.1.1, headless rendering and C6's reader. 4.1: the last release
#                          with the legacy EEVEE that scripts/render_fbx.py drives, and Python 3.11
#                          like the venv, whose packages render_fbx.py imports.
#   third_party/fbxsdk/    the Autodesk FBX SDK's Python wheel, which `uv sync --group fbx` installs.
#                          Proprietary: free to use, never committed or redistributed. Read
#                          https://aps.autodesk.com/developer/overview/fbx-sdk, then pass
#                          --accept-fbx-license; without it only Blender is fetched.
#
#   scripts/fetch_third_party.sh [--accept-fbx-license]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

BLENDER=blender-4.1.1-linux-x64
if [[ -x "$ROOT/third_party/blender/blender" ]]; then
  echo "already present: third_party/blender"
else
  curl -fL --retry 3 -o "$TMP/$BLENDER.tar.xz" \
    "https://download.blender.org/release/Blender4.1/$BLENDER.tar.xz"
  mkdir -p "$ROOT/third_party/blender"
  tar xJf "$TMP/$BLENDER.tar.xz" -C "$ROOT/third_party/blender" --strip-components=1
  echo "installed: third_party/blender"
fi

[[ "${1:-}" == "--accept-fbx-license" ]] || exit 0
WHEEL=fbx-2020.3.11-cp311-cp311-manylinux1_x86_64.whl
if [[ -f "$ROOT/third_party/fbxsdk/$WHEEL" ]]; then
  echo "already present: third_party/fbxsdk/$WHEEL"
  exit 0
fi
SDK=fbx2020311_fbxpythonsdk_linux
curl -fL --retry 3 -o "$TMP/$SDK.tar.gz" \
  "https://damassets.autodesk.net/content/dam/autodesk/www/files/$SDK.tar.gz"
tar xzf "$TMP/$SDK.tar.gz" -C "$TMP"
chmod +x "$TMP/$SDK"
mkdir -p "$TMP/sdk" "$ROOT/third_party/fbxsdk"
# The installer asks for the license; --accept-fbx-license is where it was accepted.
(cd "$TMP" && { yes yes || true; } | "./$SDK" sdk >/dev/null)
mv "$TMP/sdk/$WHEEL" "$ROOT/third_party/fbxsdk/"
echo "installed: third_party/fbxsdk/$WHEEL (now: uv sync --group fbx)"
