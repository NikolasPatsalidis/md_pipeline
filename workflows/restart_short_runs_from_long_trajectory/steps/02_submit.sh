#!/bin/bash
# 02  Start every short run prepared by 01: "$SUBMIT run_short.sh" inside each sh<t>/ folder
#     (SUBMIT=sbatch on a cluster, or bash to run them one after the other here).
#     SKIP_FIRST=yes leaves out sh<START_NS>, which the long run itself covers.
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"

for t in $(seq "$START_NS" "$STRIDE_NS" "$((END_NS - 1))"); do
    D="$RUN/sh$t"
    if [ "$t" = "$START_NS" ] && [ "$SKIP_FIRST" = yes ]; then echo "skipping sh$t"; continue; fi
    need "$D/run_short.sh"
    echo "=== $SUBMIT sh$t/run_short.sh"
    (cd "$D" && $SUBMIT run_short.sh)
done
echo "== 02 done"
