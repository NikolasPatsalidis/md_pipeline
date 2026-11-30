#!/bin/bash
# 07  Ligand/solvent filling, one job per dcrit:  sbatch steps/07_fill.sh 0.5
#     Centre the system (translation, whole molecules), compute ligand and solvent
#     counts for W_LIGAND (ideal mixing of bulk densities), gmx insert-molecules of the
#     ligand, gmx solvate (3-site water renamed to SOLVENT), energy minimisation.
#                                           -> ads_<dcrit>/07_fill/md.gro
# ---- scheduler: fill in for your cluster (submit from the run folder) --------
##SBATCH --job-name=07_fill
##SBATCH --time=02:00:00
##SBATCH --nodes=1
##SBATCH --ntasks-per-node=...
# module load gromacs/...
# source ~/venvs/mdp/bin/activate       # python3 with numpy/numba (md_pipeline)
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"
DCRIT=${1:?usage: 07_fill.sh <dcrit>, one of: $DCRITS}
A="$RUN/ads_$DCRIT"
need "$A/06_nvt/md.gro"

D="$A/07_fill"; mkdir -p "$D"; cd "$D"
if [ ! -f filled.gro ]; then
    # 1) centre: particle COM to the box middle, whole molecules
    py molnum_gro.py "$A/06_nvt/md.gro" nvt_molnum.gro $ITPS_ALL
    py center_whole_box.py nvt_molnum.gro centered.gro "$BOX_FINAL" $ITPS_MD

    # 2) composition
    py precalc_ligand_solvent.py centered.gro "$W_LIGAND" "$NP_DENSITY" "$POLYMER_DENSITY" "$LIGAND_DENSITY" \
        "$SOLVENT_DENSITY" "$FF/particle.itp" "$FF/$POLYMER.itp" "$FF/$LIGAND.itp" "$FF/$SOLVENT.itp"
    source calculated_params.sh

    # 3) ligand at random positions and orientations, no overlap
    $GMX insert-molecules -f centered.gro -ci "$FF/ligand.gro" -nmol "$ligand_nmols" -try 500 -o with_ligand.gro
    nlig_at=$(sed -n 2p "$FF/ligand.gro")
    echo "$LIGAND inserted: $(( ($(sed -n 2p with_ligand.gro) - $(sed -n 2p centered.gro)) / nlig_at )) of $ligand_nmols"

    # 4) water in the remaining space, SOL/OW/HW1/HW2 -> $SOLVENT/$SOLVENT_ATOMS
    $GMX solvate -cp with_ligand.gro -cs spc216.gro -maxsol "$solvent_nmols" -o with_sol.gro
    read -r OW HW1 HW2 <<< "$SOLVENT_ATOMS"
    awk -v r="$SOLVENT" -v o="$OW" -v h1="$HW1" -v h2="$HW2" 'NR > 2 && substr($0, 6, 5) == "SOL  " {
            at = substr($0, 11, 5); gsub(/ /, "", at)
            if (at == "OW") at = o; else if (at == "HW1") at = h1; else if (at == "HW2") at = h2
            $0 = substr($0, 1, 5) sprintf("%-5s%5s", r, at) substr($0, 16) }
         { print }' with_sol.gro > filled.gro
fi
write_top topol.top filled.gro

# 5) energy minimisation
render em.mdp.template em.mdp NSTEPS="$EM_NSTEPS" FOURIER="$EM_FOURIER"
run_md em.mdp filled.gro
echo "== 07 done: $D/md.gro"
