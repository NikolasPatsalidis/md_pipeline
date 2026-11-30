# Settings of read_confined_polymer_on_alumina_system. Edit THIS COPY in your run folder
# (local_runs/read_confined_polymer_on_alumina_system/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)

# --- input (test data: cis-1,4 polybutadiene film on an alumina slab) ----------------
GRO=data/confout.gro
ITPS="data/topol_UA_PB30.itp data/alu_to.itp"   # polymer itp(s) first, particle/surface itp last
TRR=data/twh.trr

# --- confinement -----------------------------------------------------------------
CONFTYPE=zdir                 # zdir (slab, distance along z), spherical_particle, ...
PARTICLE=ALU                  # molecule name of the confining particle/surface
POLYMER=PB                    # molecule name of the polymer

# --- settings ----------------------------------------------------------------------
MAX_FRAMES=                   # read at most this many frames (empty: all)
NPRINT=10                     # entries printed per array
