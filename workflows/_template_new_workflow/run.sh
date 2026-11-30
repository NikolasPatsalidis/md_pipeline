#!/bin/bash
# <workflow_name>: <one line of what it does>.
# Run from the run folder (a copy of this workflow in local_runs/):   bash run.sh
# ---- scheduler: uncomment and fill in to submit with sbatch run.sh -----------------
##SBATCH --job-name=<name>
##SBATCH --time=01:00:00
##SBATCH --ntasks=1
# module load gromacs/...
# source ~/venvs/mdp/bin/activate      # python environment with md_pipeline
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$RUN_DIR"
source config.sh
[ -n "${MDP_ROOT:-}" ] && export PYTHONPATH="$MDP_ROOT${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p output

for f in "$GRO" "$TRR" $ITPS; do
    [ -f "$f" ] || { echo "missing $f (run: bash get_test_data.sh, or edit config.sh)"; exit 1; }
done

echo "== 1/1 <step>"
$PYTHON python/run.py --gro "$GRO" --itps $ITPS --trr "$TRR" --out output/result.pickle
echo "== done: output/"
