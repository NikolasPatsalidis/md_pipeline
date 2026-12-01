# Settings of compute_properties_with_supraclass. Edit THIS COPY in your run folder
# (local_runs/compute_properties_with_supraclass/<run>/). Paths relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # repo folder, if md_pipeline is not pip-installed (start_run.sh fills it)
MAX_FRAMES=                   # read at most this many frames per trajectory (empty: all)
EXAMPLES="segmental residence multiple"   # which parts to run (see README)

# --- example 1 (segmental): confined polymer, segmental dynamics per conformation -------------
SEG_GRO=data/system1/confout.gro
SEG_ITPS="data/system1/topol_UA_PB30.itp data/system1/alu_to.itp"
SEG_TRR=data/system1/tnj.trr
SEG_CONFTYPE=zdir
SEG_POLYMER=PB
SEG_PARTICLE=ALU
SEG_REFERENCE=ALU
SEG_ADSORPTION_INTERVAL="0.7 1.1"
SEG_VECTOR=4                  # topol_vec: 1-4 backbone segments
SEG_CONFORMATIONS="train tail free"
SEG_PROP=P1
SEG_FILT_OPTION=strict        # dynOptions: filt_option
SEG_EVERY=10                  # dynOptions: every n-th time origin (block_average=True)

# --- example 2 (residence) and 3 (multiple): gases across a PVDF / ionic-liquid membrane ------
GAS_GRO=data/system5/confout.gro
GAS_ITPS="data/system5/CO2.itp data/system5/N2.itp data/system5/bmim+.itp data/system5/tf2N-.itp data/system5/PVDF.itp data/system5/WM.itp"
GAS_TRR=data/system5/tnj.trr
GAS_MOLECULES="CO2 N2"        # residence dynamics of these molecules
GAS_LAYERS="0 22, 22.5 23.5, 23.5 28, 28 1000"   # nm along z: gas phase, PVDF/gas interface, PVDF, ionic liquid
GAS_LAYER_NAMES="gas phase;PVDF/gas interface;PVDF phase;ionic liquid"
# multiple trajectories: space = consecutive parts (concatenated in time),
# "+" = replicas averaged together; e.g. three short runs averaged, then the long run
GAS_MULTI="data/system5/tnj0.trr+data/system5/tnj75.trr+data/system5/tnj150.trr data/system5/tnj.trr"
