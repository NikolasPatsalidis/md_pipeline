# Settings of make_nanoshapes_with_nanoshape_tool. Edit THIS COPY in your run folder
# (local_runs/make_nanoshapes_with_nanoshape_tool/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder (start_run.sh fills it); the tool is $MDP_ROOT/tools/make_nanoshape_tool.py

# --- input material sets: name -> "gro itp top" (bulk crystal, or a slab for wrapping) -----------
BULK="data/ALUbulk.gro data/ALUbulk.itp data/ALU.top"      # bulk alpha-alumina
SLAB="data/ALU.gro data/ALU.itp data/ALU.top"              # alumina slab (surface) for wrapping

# --- shapes to build, one per line:  <prefix> | <input set> | <make_nanoshape_tool arguments> --------
# -s pore|sphere|tube|wrap; -d diameter (tube: inner), -od outer diameter, -b box x y z, -l length (nm);
# -k position-restraint springs (kJ/mol/nm^2, -1: none); -sth surface thickness; -nocut 1: infinite wrap.
# Output: output/<prefix>_<shape>/<prefix>_<shape>.gro/.top/.itp
SHAPES="
p1 | BULK | -s pore   -d 6.0 -b 7 7 11  -l 10.0 -sth 0.35
p2 | BULK | -s pore   -d 7.0 -b 14 13 12 -l 10.0 -k 10000
s1 | BULK | -s sphere -d 5.0 -b 10 10 10 -k 10000
t1 | BULK | -s tube   -d 5.0 -od 10 -b 12 12 8  -l 5 -k 10000
t2 | BULK | -s tube   -d 0   -od 8  -b 12 12 12 -l 9 -k 10000
w1 | SLAB | -s wrap   -d 10  -b 15 15 15 -l 10 -k 10000
w2 | SLAB | -s wrap   -d 10  -b 18 18 18 -l 8 -nocut 1 -k 10000
"
