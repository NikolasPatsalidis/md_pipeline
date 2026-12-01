# Settings of read_gromacs_system_and_inspect_attributes. Edit THIS COPY in your run folder
# (local_runs/read_gromacs_system_and_inspect_attributes/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)

# --- input (test data: bulk cis-1,4 polybutadiene, 200 x 30-mers, united atom) -------
GRO=data/confout.gro          # one frame: topology order and atom names
ITPS="data/topol_UA_PB30.itp" # molecule itp(s), space separated
TOP=data/cisPB-UA.top         # topology with the force field (empty: no force-field info)
TRR=data/twh.trr              # trajectory (trr, or gro)

# --- settings -----------------------------------------------------------------
MAX_FRAMES=                   # read at most this many frames (empty: all)
NPRINT=10                     # entries printed per dictionary/array
