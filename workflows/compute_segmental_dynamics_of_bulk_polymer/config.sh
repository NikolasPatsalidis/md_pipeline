# Settings of compute_segmental_dynamics_of_bulk_polymer. Edit THIS COPY in your run folder
# (local_runs/compute_segmental_dynamics_of_bulk_polymer/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)

# --- input (test data: bulk cis-1,4 polybutadiene, 200 x 30-mers) -------------------------
GRO=data/confout.gro
ITPS="data/topol_UA_PB30.itp"
TOP=data/cisPB-UA.top
TRR_WHOLE=data/twh.trr        # whole molecules: orientations (P1)
TRR_NOJUMP=data/tnj.trr       # no-jump (gmx trjconv -pbc nojump): displacements (MSD), filters
MAX_FRAMES=                   # read at most this many frames (empty: all; e.g. 200 for a quick test)

# --- what to compute (selectors are md_pipeline 'topol_vec' values) -------------------------
# entries separated by ";": a number n = segment between atoms n-1 bonds apart along the backbone,
# a molecule name = end-to-end vector / whole molecule, "PB 10" = 1-10 segments of PB only
P1_SEGMENTS="4;8;16;32;64;120;PB"        # P1(t) of these vectors (whole trajectory)
MSD_SEGMENTS="4;PB 10;120;PB"            # MSD(t) of the centres of mass of these segments (no-jump)
LAYER_VECTOR="C CD CD C"                 # bond-type sequence defining the vector for the z layers
Z_LAYERS="0 3, 3 6, 6 9"                 # nm, z intervals (populations) for the filtered P1
