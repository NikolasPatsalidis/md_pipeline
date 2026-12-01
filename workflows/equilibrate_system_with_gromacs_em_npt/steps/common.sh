# Sourced by every step script: settings, paths and helper functions.

RUN=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)    # run folder
source "$RUN/config.sh"

# number of MD steps for a duration in ns (-1 stays -1)
nsteps() { awk -v ns="$1" -v dt="$DT" 'BEGIN { if (ns < 0) print -1; else printf "%d\n", ns*1000/dt + 0.5 }'; }

# render an mdp template: render <template> <out> KEY=VALUE ...  (common keys from config.sh)
render() {
    local tpl="$RUN/mdp/$1" out=$2; shift 2
    local args=(-e "s|@DT@|$DT|g" -e "s|@NSTLOG@|$NSTLOG|g" -e "s|@NSTENERGY@|$NSTENERGY|g"
                -e "s|@NSTXOUT@|$NSTXOUT|g" -e "s|@RC@|$RC|g" -e "s|@DEFINE@|$DEFINE|g"
                -e "s|@PERIODIC_MOLECULES@|$PERIODIC_MOLECULES|g" -e "s|@CONSTRAINTS@|$CONSTRAINTS|g"
                -e "s|@TEMP@|$TEMP|g" -e "s|@BAROSTAT@|$BAROSTAT|g" -e "s|@TAU_P@|$TAU_P|g")
    for kv in "$@"; do args+=(-e "s|@${kv%%=*}@|${kv#*=}|g"); done
    sed "${args[@]}" "$tpl" > "$out"
    if grep -q "@[A-Z0-9_]*@" "$out"; then
        echo "unfilled placeholders in $out:"; grep "@[A-Z0-9_]*@" "$out"; exit 1
    fi
}

# grompp (only once) and mdrun with checkpoint continuation, output md.*
# run_md <mdp> <conf> [checkpoint of the previous run]
# -r: reference positions for position restraints (harmless without them)
run_md() {
    local mdp=$1 conf=$2 cpt=${3:-}
    if [ ! -f md.tpr ]; then
        $GMX grompp -f "$mdp" -c "$conf" -r "$conf" -p "$RUN/$TOP" -o md.tpr -po mdout.mdp \
            ${cpt:+-t "$cpt"} -maxwarn "$MAXWARN"
    fi
    $GMX mdrun -deffnm md -cpi md.cpt $MDRUN_FLAGS
}

need() { for f in "$@"; do [ -f "$f" ] || { echo "missing $f (run the previous step first, or bash get_test_data.sh)"; exit 1; }; done; }
