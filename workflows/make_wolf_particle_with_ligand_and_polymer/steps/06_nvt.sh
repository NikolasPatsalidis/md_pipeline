#!/bin/bash
# 06  NVT in the fixed BOX_FINAL box at NVT_T for NVT_NS (default 300 K, 10 ns),
#     one job per dcrit:  sbatch steps/06_nvt.sh 0.5
#                                           -> ads_<dcrit>/06_nvt/md.gro
#     Interrupted? Submit again with the same dcrit: continues from md.cpt.
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=06_nvt
##SBATCH --time=...
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
# source ~/venvs/mdp/bin/activate       # python3 environment
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
DCRIT=${1:?usage: 06_nvt.sh <dcrit>, one of: $DCRITS}
A="$RUN/ads_$DCRIT"
need "$A/start.gro" "$A/topol.top"

D="$A/06_nvt"; mkdir -p "$D"; cd "$D"
cp "$A/topol.top" .
render nvt.mdp.template nvt.mdp NSTEPS="$(nsteps "$NVT_NS")" TEMP="$NVT_T"
run_md nvt.mdp "$A/start.gro"
echo "== 06 done: $D/md.gro"
