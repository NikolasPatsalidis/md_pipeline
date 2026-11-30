#!/bin/bash
# 00b Force field (minutes, login node is fine).
#     CHARMM polymer/solvent + CHARMM-GUI CGenFF ligand, merged into one forcefield, then
#     the metal-molecule interactions by SURFACE_INTERACTIONS:
#       fitted: surface_ff/match_atom_types_for_surface_interactions.py splits the atom types
#               of polymer, ligand and solvent by molecule and environment and adds the
#               metal-X LJ pairs of data/$SURFACE_TABLE; verify_ff.py checks the result
#       lb:     the CHARMM types as they are; GROMACS mixes the metal atom type with
#               every other type by Lorentz-Berthelot
#     writes ff/ (itps + molecule templates).
# ---- scheduler: fill in if you submit it (sbatch steps/00b_forcefield.sh) ----
##SBATCH --job-name=00b_ff
##SBATCH --time=00:30:00
##SBATCH --ntasks=1
# source ~/venvs/mdp/bin/activate       # python3 environment
set -euo pipefail
RUN_DIR=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
source "$RUN_DIR/steps/common.sh"

LIG_ITP="$IN/$LIGAND_DIR/gromacs/$LIGAND.itp"
LIG_FF="$IN/$LIGAND_DIR/gromacs/charmm36.itp"
LIG_PRM="$IN/$LIGAND_DIR/$LIG/$LIG.prm"
LIG_PDB="$IN/$LIGAND_DIR/ligandrm.pdb"
need "$IN/$PARTICLE_GRO" "$IN/$PARTICLE_ITP" "$IN/$POLYMER_GRO" "$IN/$POLYMER_ITP" "$IN/$CHARMM_FF" \
     "$IN/$SOLVENT_ITP" "$LIG_ITP" "$LIG_FF" "$LIG_PRM" "$LIG_PDB"
grep -Eq "^\s*$NP_ELEMENT\s" "$IN/$CHARMM_FF" || { echo "$CHARMM_FF has no $NP_ELEMENT atom type: add its [ atomtypes ] line"; exit 1; }
case $SURFACE_INTERACTIONS in
    fitted)
        TABLE="$IN/$SURFACE_TABLE"
        [ -f "$TABLE" ] || { echo "SURFACE_INTERACTIONS=fitted needs $TABLE (group pair sigma[A] epsilon[kcal/mol]); or set SURFACE_INTERACTIONS=lb"; exit 1; }
        if awk -v m="$NP_ELEMENT" 'NF && $1 !~ /^#/ && $1 !~ "^"m"/" {bad = 1} END {exit !bad}' "$TABLE"; then
            echo "$TABLE: every group must start with $NP_ELEMENT/"; exit 1
        fi ;;
    lb) ;;
    *) echo "SURFACE_INTERACTIONS=$SURFACE_INTERACTIONS: use fitted or lb"; exit 1 ;;
esac

B="$RUN/ff_build"
mkdir -p "$B" "$FF"
find "$B" -mindepth 1 -depth -delete 2>/dev/null || true
mkdir -p "$B/toppar"
cd "$B"

# molecule itps; the polymer residue names become the moleculetype name
awk -v n="$POLYMER" '/^\s*\[/{f=($0 ~ /\[ *atoms *\]/)} f && NF >= 8 && $1 !~ /^;/ {$4 = n} {print}' \
    "$IN/$POLYMER_ITP" > "toppar/$POLYMER.itp"
cp "$IN/$SOLVENT_ITP" "toppar/$SOLVENT.itp"
cp "$IN/$PARTICLE_ITP" toppar/particle.itp
cp "$LIG_ITP" "toppar/$LIGAND.itp"
cp "$LIG_PRM" toppar/

# one forcefield: polymer/solvent + ligand-only entries; ligand torsions as CHARMM uses them
py merge_ff.py "$IN/$CHARMM_FF" "$LIG_FF" toppar/forcefield.itp
py fix_dihedrals_from_prm.py toppar/forcefield.itp "toppar/$LIG.prm"

if [ "$SURFACE_INTERACTIONS" = fitted ]; then
    cat > topol.top <<EOF
#include "toppar/forcefield.itp"
#include "toppar/$POLYMER.itp"
#include "toppar/$LIGAND.itp"
#include "toppar/$SOLVENT.itp"
#include "toppar/particle.itp"

[ system ]
force field build

[ molecules ]
$PARTICLE 1
$POLYMER 1
$LIGAND 1
$SOLVENT 1
EOF
    cp "$TABLE" surface_table.txt
    cp "$RUN/surface_ff/match_atom_types_for_surface_interactions.py" "$RUN/surface_ff/grotop.py" .
    python3 match_atom_types_for_surface_interactions.py --metal "$NP_ELEMENT" --table surface_table.txt \
        --molecules "$POLYMER" "$LIGAND" "$SOLVENT" --alias $TABLE_ALIASES \
        > match_atom_types.log 2>&1 || { tail match_atom_types.log; exit 1; }
    grep -q "Checks ok" match_atom_types.log || { echo "atom type matching failed, see $B/match_atom_types.log"; exit 1; }
    py verify_ff.py "$NP_ELEMENT" surface_table.txt "$POLYMER" "$LIGAND" "$SOLVENT" --alias $TABLE_ALIASES
    cp toppar/forcefield_AL.itp "$FF/forcefield.itp"
    for m in "$POLYMER" "$LIGAND" "$SOLVENT"; do cp "toppar/${m}_AL.itp" "$FF/$m.itp"; done
else
    # lb: optional sigma/epsilon of the metal atom type, then the CHARMM files as they are
    if [ -n "${METAL_SIGMA:-}" ] || [ -n "${METAL_EPSILON:-}" ]; then
        [ -n "${METAL_SIGMA:-}" ] && [ -n "${METAL_EPSILON:-}" ] || { echo "set both METAL_SIGMA and METAL_EPSILON (or neither)"; exit 1; }
        awk -v m="$NP_ELEMENT" -v s="$METAL_SIGMA" -v e="$METAL_EPSILON" '
            /^\s*\[/ {f = ($0 ~ /\[ *atomtypes *\]/)}
            f && $1 == m {
                c = index($0, ";"); body = c ? substr($0, 1, c - 1) : $0; rest = c ? " " substr($0, c) : ""
                n = split(body, w, " "); w[n - 1] = s; w[n] = e          # last two columns: sigma epsilon
                line = w[1]; for (i = 2; i <= n; i++) line = line "  " w[i]
                print line rest; next }
            {print}' toppar/forcefield.itp > toppar/forcefield_lb.itp
        mv toppar/forcefield_lb.itp toppar/forcefield.itp
    fi
    comb=$(awk '/\[ *defaults/ {f = 1; next} f && NF && $1 !~ /^;/ {print $2; exit}' toppar/forcefield.itp)
    [ "$comb" = 2 ] || echo "WARNING: comb-rule $comb in [ defaults ] (Lorentz-Berthelot is 2)"
    if awk -v m="$NP_ELEMENT" '/^\s*\[/ {f = ($0 ~ /nonbond_params/)} f && ($1 == m || $2 == m) {x = 1} END {exit !x}' toppar/forcefield.itp; then
        echo "NOTE: [ nonbond_params ] has $NP_ELEMENT pairs; these override Lorentz-Berthelot for those pairs"
    fi
    echo "$NP_ELEMENT atom type: $(awk -v m="$NP_ELEMENT" '/^\s*\[/ {f = ($0 ~ /atomtypes/)} f && $1 == m' toppar/forcefield.itp)"
    cp toppar/forcefield.itp "$FF/forcefield.itp"
    for m in "$POLYMER" "$LIGAND" "$SOLVENT"; do cp "toppar/$m.itp" "$FF/$m.itp"; done
fi
cp toppar/particle.itp "$FF/"

# molecule templates for gmx: residue names = moleculetype names
awk -v n="$POLYMER" 'NR == 2 {N = $1} NR > 2 && NR <= N + 2 {$0 = substr($0, 1, 5) sprintf("%-5s", n) substr($0, 11)} {print}' \
    "$IN/$POLYMER_GRO" > "$FF/polymer.gro"
cp "$IN/$PARTICLE_GRO" "$FF/particle.gro"
awk -v r="$LIGAND" '/^(ATOM|HETATM)/ {n++; nm[n] = substr($0, 13, 4); gsub(/ /, "", nm[n])
       x[n] = substr($0, 31, 8)/10; y[n] = substr($0, 39, 8)/10; z[n] = substr($0, 47, 8)/10}
     END {print r " from CHARMM-GUI ligandrm.pdb"; printf "%5d\n", n
          for (i = 1; i <= n; i++) printf "%5d%-5s%5s%5d%8.3f%8.3f%8.3f\n", 1, r, nm[i], i, x[i], y[i], z[i]
          printf "%10.5f%10.5f%10.5f\n", 1, 1, 1}' "$LIG_PDB" > "$FF/ligand.gro"

# atom names and order of the templates must match the itps
python3 - "$FF" "$POLYMER" "$LIGAND" "$PARTICLE" <<'EOF'
import sys
from itp_tools import itp_sections, read_gro   # PYTHONPATH from common.sh
ff, polymer, ligand, particle = sys.argv[1:5]
for gro, itp, res in [('polymer.gro', f'{polymer}.itp', polymer), ('ligand.gro', f'{ligand}.itp', ligand),
                      ('particle.gro', 'particle.itp', particle)]:
    _, atoms, _ = read_gro(f'{ff}/{gro}')
    names_gro = [l[10:15].strip() for l in atoms]
    names_itp = [w[4] for w in itp_sections(f'{ff}/{itp}')['atoms']]
    resn = {l[5:10].strip() for l in atoms}
    if names_gro != names_itp or resn != {res}:
        sys.exit(f'{gro} does not match {itp} (atom names/order or residue name {resn})')
    print(f'{gro}: {len(atoms)} atoms, residue {res}, matches {itp}')
EOF
echo "== 00b done ($SURFACE_INTERACTIONS): force field in $FF"
