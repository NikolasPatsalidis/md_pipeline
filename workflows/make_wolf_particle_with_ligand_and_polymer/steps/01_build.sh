#!/bin/bash
# 01  Particle in the middle of a large box + NPOLYMER polymer chains (gmx insert-molecules),
#     then energy minimisation.            -> 01_build/md.gro
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=01_build
##SBATCH --time=01:00:00
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
# source ~/venvs/mdp/bin/activate       # python3 environment
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
need "$FF/forcefield.itp" "$FF/particle.gro" "$FF/polymer.gro"

D="$RUN/01_build"; mkdir -p "$D"; cd "$D"
if [ ! -f built.gro ]; then
    $GMX editconf -f "$FF/particle.gro" -o particle_box.gro -box "$BOX0" -c
    $GMX insert-molecules -f particle_box.gro -ci "$FF/polymer.gro" -nmol "$NPOLYMER" -try 1000 -o built.gro
fi
write_top topol.top built.gro
nins=$(awk -v n="$POLYMER" '/\[ *molecules/ {f = 1} f && $1 == n {print $2}' topol.top)
[ "$nins" = "$NPOLYMER" ] || echo "WARNING: $nins of $NPOLYMER chains inserted (larger BOX0 or more -try)"

render em.mdp.template em.mdp NSTEPS="$EM_NSTEPS" FOURIER="$EM_FOURIER"
run_md em.mdp built.gro
echo "== 01 done: $D/md.gro"
