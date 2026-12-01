#!/bin/bash
# compute_properties_with_supraclass: segmental and residence dynamics with supraClass, single and multiple trajectories
# Run from the run folder (a copy of this workflow in local_runs/):   bash run.sh
# ---- scheduler: uncomment and fill in to submit with sbatch run.sh -----------------
##SBATCH --job-name=compute_propert
##SBATCH --time=08:00:00
##SBATCH --ntasks=1
##SBATCH --cpus-per-task=8
# source ~/venvs/mdp/bin/activate      # python environment with md_pipeline
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")" && pwd)}
cd "$RUN_DIR"
set -a; source config.sh; set +a       # settings -> environment, read by python/run.py
[ -n "${MDP_ROOT:-}" ] && export PYTHONPATH="$MDP_ROOT${PYTHONPATH:+:$PYTHONPATH}"
export MPLBACKEND=Agg                  # figures are written to files, no window
mkdir -p output
$PYTHON python/run.py 2>&1 | tee output/run.log
echo "== done: results in $RUN_DIR/output"
