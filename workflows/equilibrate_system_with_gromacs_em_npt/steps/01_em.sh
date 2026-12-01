#!/bin/bash
# 01  Energy minimisation (steepest descent) of the start configuration.
#                                           -> 01_em/md.gro
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=01_em
##SBATCH --time=01:00:00
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
need "$RUN/$GRO" "$RUN/$TOP"

D="$RUN/01_em"; mkdir -p "$D"; cd "$D"
render em.mdp.template em.mdp NSTEPS="$EM_NSTEPS"
run_md em.mdp "$RUN/$GRO"
echo "== 01 done: $D/md.gro"
