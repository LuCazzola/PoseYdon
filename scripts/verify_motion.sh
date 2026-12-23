#!/usr/bin/env bash
# The verifier in one command: build, read in Blender (C6), judge.
#   scripts/verify_motion.sh [--data D] (--rig R [--clip C] | --smoke) [--out DIR]
#   scripts/verify_motion.sh file FILE.fbx|FILE.glb|FILE.bvh (--reference REF | --rig R --data D [--clip GEN.npz]) [--out DIR]
# Needs third_party/blender (scripts/fetch_third_party.sh) or $BLENDER, and for an FBX `uv sync --group fbx` (a GLB needs no SDK).
# A rig that fails to build is reported and the others still run; the exit status is non-zero if
# any build or judge was.
set -uo pipefail
cd "$(dirname "$0")/.."
out=tmp/verify
args=()
while [ $# -gt 0 ]; do
  case $1 in
    --out) out=$2; shift 2 ;;
    *) args+=("$1"); shift ;;
  esac
done
usage() { sed -n '2,4p' "$0" | cut -c3- >&2; exit 2; }
case " ${args[*]:-} " in *" --rig "* | *" --smoke "* | " file "*) ;; *) usage ;; esac
sdk=(uv run --quiet scripts/verify_motion.py)
blender=("${BLENDER:-third_party/blender/blender}" -b --python tools/verify/blender_read.py --)
code=0
if [ "${args[0]:-}" = file ]; then  # one file: make the case, read it in Blender, judge
  run=$("${sdk[@]}" "${args[@]}" --case-only --out "$out" | head -1) || true
  run=${run%%: *}
  [ -f "$run/case.json" ] || { echo "no run directory from: file ${args[*]:1}" >&2; exit 1; }
  "${blender[@]}" "$run" >/dev/null || code=1
  "${sdk[@]}" judge "$run" || code=1
  exit $code
fi
built=$("${sdk[@]}" build "${args[@]}" --out "$out") || code=1
grep FAILED <<<"$built" >&2
runs=0 judged=0
for run in $(grep -v -e FAILED -e '^smoke: ' <<<"$built"); do
  [ -f "$run/case.json" ] || continue  # build prints a run directory per rig, and `<rig>: FAILED ...` lines
  runs=$((runs + 1))
  # Blender is a side reader (C6): its failure is the report's line, not the exit status.
  "${blender[@]}" "$run" >/dev/null || true
  "${sdk[@]}" judge "$run" || code=1
  # A judge that crashes prints no line of its own, and `build` started the directory with no report.
  if [ -f "$run/report.txt" ]; then judged=$((judged + 1)); else echo "$run: ERROR the judge left no report"; code=1; fi
done
# The last lines: each dataset of the smoke set, built or skipped, then the count of runs that got a verdict.
grep '^smoke: ' <<<"$built"
echo "judged $judged of $runs runs"
exit $code
