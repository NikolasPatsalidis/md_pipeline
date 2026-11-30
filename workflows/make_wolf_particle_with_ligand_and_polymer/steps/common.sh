# Sourced by every step script: settings, paths and helper functions.

RUN=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)    # run folder
source "$RUN/config.sh"
export PYTHONPATH="$RUN/python${MDP_ROOT:+:$MDP_ROOT}${PYTHONPATH:+:$PYTHONPATH}"

IN="$RUN/data"                                 # input files (test data or your own)
FF="$RUN/ff"                                   # force field and molecule templates (step 00b)
ITPS_ALL="$FF/particle.itp $FF/$POLYMER.itp $FF/$LIGAND.itp $FF/$SOLVENT.itp"
# md_pipeline: polymer itp first, particle itp last (ff built from the last itp)
ITPS_MD="$FF/$POLYMER.itp $FF/particle.itp"
LIG=$(echo "$LIGAND" | tr 'A-Z' 'a-z')         # CHARMM-GUI writes <ligand lowercase>/<ligand lowercase>.prm

# bulk density of the particle element
case $NP_ELEMENT in
    Au) NP_DENSITY=19.32 ;;
    Ag) NP_DENSITY=10.49 ;;
    *)  echo "NP_ELEMENT=$NP_ELEMENT: only Au and Ag are known"; exit 1 ;;
esac

py() { python3 "$RUN/python/$1" "${@:2}"; }

# number of MD steps for a duration in ns (-1 stays -1)
nsteps() { awk -v ns="$1" -v dt="$DT" 'BEGIN { if (ns < 0) print -1; else printf "%d\n", ns*1000/dt + 0.5 }'; }

# render an mdp template: render <template> <out> KEY=VALUE ...
render() {
    local tpl="$RUN/mdp/$1" out=$2; shift 2
    local args=(-e "s|@DT@|$DT|g" -e "s|@NSTLOG@|$NSTLOG|g" -e "s|@NSTENERGY@|$NSTENERGY|g"
                -e "s|@NSTCALCENERGY@|$NSTCALCENERGY|g" -e "s|@NSTXOUT@|$NSTXOUT|g")
    for kv in "$@"; do args+=(-e "s|@${kv%%=*}@|${kv#*=}|g"); done
    sed "${args[@]}" "$tpl" > "$out"
    if grep -q "@[A-Z0-9_]*@" "$out"; then
        echo "unfilled placeholders in $out:"; grep "@[A-Z0-9_]*@" "$out"; exit 1
    fi
}

# write a topology with all molecule types and the [ molecules ] of a gro
write_top() {
    local top=$1 gro=$2
    cat > "$top" <<EOF
; $PARTICLE + $POLYMER_LABEL + $LIGAND_LABEL + $SOLVENT_LABEL, CHARMM force field with
; $SURFACE_INTERACTIONS $NP_ELEMENT-molecule interactions (step 00b)
#include "$FF/forcefield.itp"
#include "$FF/$POLYMER.itp"
#include "$FF/$LIGAND.itp"
#include "$FF/$SOLVENT.itp"
#include "$FF/particle.itp"

[ system ]
$PARTICLE $POLYMER_LABEL $LIGAND_LABEL $SOLVENT_LABEL

[ molecules ]
EOF
    LIGAND="$LIGAND" SOLVENT="$SOLVENT" py update_molecules.py "$gro" "$top" $ITPS_ALL
}

# grompp (only once) and mdrun with checkpoint continuation, output md.*
# run_md <mdp> <conf> [checkpoint of the previous run]
run_md() {
    local mdp=$1 conf=$2 cpt=${3:-}
    if [ ! -f md.tpr ]; then
        $GMX grompp -f "$mdp" -c "$conf" -p topol.top -o md.tpr -po mdout.mdp \
            ${cpt:+-t "$cpt"} -maxwarn "$MAXWARN"
    fi
    $GMX mdrun -deffnm md -cpi md.cpt $MDRUN_FLAGS
}

need() { for f in "$@"; do [ -f "$f" ] || { echo "missing $f (run the previous step first)"; exit 1; }; done; }
