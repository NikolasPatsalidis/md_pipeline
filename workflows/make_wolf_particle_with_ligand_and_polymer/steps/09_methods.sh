#!/bin/bash
# 09  Methods paragraph of this run (seconds; run any time, e.g. after 08).
#     Settings from config.sh; particle size, chains kept, ligand/solvent inserted and
#     NPT time from the run folder when available, otherwise $X$.
#                                           -> METHODS.md
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
set -a                                 # export the config.sh settings to python
source "$RUN_DIR/steps/common.sh"
set +a

py methods_text.py "$RUN" "$RUN/METHODS.md"
cat "$RUN/METHODS.md"
echo "== 09 done: $RUN/METHODS.md"
