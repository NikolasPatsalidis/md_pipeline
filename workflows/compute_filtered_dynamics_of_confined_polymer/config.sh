# Settings of compute_filtered_dynamics_of_confined_polymer. Edit THIS COPY in your run folder
# (local_runs/compute_filtered_dynamics_of_confined_polymer/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)

# --- input (test data: cis-1,4 polybutadiene film on an alumina slab) ----------------------
GRO=data/confout.gro
ITPS="data/topol_UA_PB30.itp data/alu_to.itp"   # polymer first, particle/surface last
TOP=data/cisPB_ALU.top
TRR=data/tnj.trr              # no-jump trajectory (gmx trjconv -pbc nojump)
MAX_FRAMES=                   # read at most this many frames (empty: all; e.g. 100 for a quick test)

# --- confinement -----------------------------------------------------------------------------
CONFTYPE=zdir
POLYMER=PB
PARTICLE=ALU
REFERENCE=ALU                 # reference_point_method (here: the alumina slab)
ADSORPTION_INTERVAL="0.7 1.1" # nm, distance range from the reference that counts as adsorbed (trains)

# --- analyses to run (any of: conformations msd adsorption tacf filt_options fs) ----------------
ANALYSES="conformations msd adsorption tacf filt_options fs"
VECTOR="C CD CD C"            # bond-type sequence of the segment vector (conformations, z layers)
CONFORMATIONS="train tail loop bridge free"
Z_LAYERS="0.7 1.1, 1.1 1.5"   # nm from the reference
MSD_SEGMENT=24                # segment length for the filtered MSD
ADSORPTION_LAYERS="0 0.4, 0.4 0.7, 0.7 1.0"   # nm, adsorption filter intervals for chains
FS_Q=0.13                     # 1/nm, q of Fs(q,t) = <cos(q (dx+dy+dz))> (md_pipeline's Fs_kernel)
FS_LAYERS="0.7 1.1, 1.1 2.0"  # nm, z layers for Fs
