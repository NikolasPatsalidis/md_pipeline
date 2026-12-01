#!/bin/bash
# Start a run of a workflow in local_runs/ (git ignores it), never inside workflows/.
#
#     bash workflows/start_run.sh <workflow> [run_name]          new run (run_name default: today's date)
#     bash workflows/start_run.sh <workflow> <run_name> --update  copy newer scripts into an existing run,
#                                                                 keeping its config.sh, data/ and results
#
# Creates local_runs/<workflow>/<run_name>/ as a copy of workflows/<workflow>/, sets MDP_ROOT in its
# config.sh (if present and empty) to this repository, and downloads the test data into data/
# (get_test_data.sh; skipped with a message when the workflow has no data link yet).
set -euo pipefail

usage() { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }
WF=${1:-}; [ -n "$WF" ] || usage
WF=${WF%/}; WF=${WF##*/}                       # accept workflows/<name>/ too
NAME=${2:-$(date +%F)}
UPDATE=${3:-}

HERE=$(cd "$(dirname "$0")" && pwd)            # workflows/
REPO=$(cd "$HERE/.." && pwd)
SRC="$HERE/$WF"
[ -d "$SRC" ] && [ "${WF#_}" = "$WF" ] || {
    echo "no workflow '$WF'. Available:"; ls -d "$HERE"/*/ | xargs -n1 basename | grep -v '^_'; exit 1; }
RUN="$REPO/local_runs/$WF/$NAME"

if [ -d "$RUN" ]; then
    [ "$UPDATE" = --update ] || { echo "$RUN exists. Use another run name, or add --update to refresh its scripts."; exit 1; }
    # everything except the settings and data of the run
    (cd "$SRC" && find . -type f ! -name config.sh ! -path './data/*') | while read -r f; do
        mkdir -p "$RUN/$(dirname "$f")"; cp "$SRC/$f" "$RUN/$f"
    done
    echo "updated the scripts of $RUN (kept config.sh, data/ and results)"
    exit 0
fi

mkdir -p "$(dirname "$RUN")"
cp -r "$SRC" "$RUN"
find "$RUN" -name '*.sh' -exec chmod +x {} +
if [ -f "$RUN/config.sh" ] && grep -q '^MDP_ROOT=\s*\(#.*\)\{0,1\}$' "$RUN/config.sh"; then
    sed -i "s|^MDP_ROOT=\s*|MDP_ROOT=$REPO   |" "$RUN/config.sh"
fi
echo "created $RUN"

if [ -f "$RUN/get_test_data.sh" ]; then
    (cd "$RUN" && bash get_test_data.sh) || echo "(no test data downloaded: put your input files in $RUN/data/)"
fi

echo
echo "next:"
echo "  cd ${RUN#$REPO/}"
echo "  # check config.sh, then follow README.md (section 'Steps')"
