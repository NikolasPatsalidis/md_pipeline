#!/bin/bash
# Copy the tutorials to local_runs/tutorials/<run_name>/ (ignored by git) and download their data there.
#     bash tutorials/start_tutorials.sh [run_name]          (run_name default: today's date)
# Then open the notebooks in that folder (jupyter lab / VS Code). Never run them in tutorials/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/.." && pwd)
NAME=${1:-$(date +%F)}
RUN="$REPO/local_runs/tutorials/$NAME"
[ -e "$RUN" ] && { echo "$RUN exists; choose another run name"; exit 1; }
mkdir -p "$RUN"
cp -r "$HERE"/*.ipynb "$HERE/figures" "$HERE/get_tutorial_data.sh" "$HERE/data_url.txt" "$RUN/"
echo "created $RUN"
(cd "$RUN" && bash get_tutorial_data.sh) || echo "(no data downloaded: copy system0 ... system5 into $RUN/)"
echo
echo "next:"
echo "  cd ${RUN#$REPO/}"
echo "  jupyter lab        # or open the folder in VS Code; start with Tutorial-0"
