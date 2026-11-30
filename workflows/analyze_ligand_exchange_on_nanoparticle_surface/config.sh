# Settings of the ligand-exchange analysis. Edit THIS COPY in your run folder
# (local_runs/analyze_ligand_exchange_on_nanoparticle_surface/<run>/), never the one in workflows/.
# Paths are relative to the run folder.

# --- software ------------------------------------------------------------------
PYTHON=python                 # python with md_pipeline installed (pip install -e <repo>)
MDP_ROOT=                     # optional: repo folder, if md_pipeline is not pip-installed

# --- input (the test data is downloaded to data/ by get_test_data.sh) -------------
GRO=data/em.gro               # start configuration of the trajectory (same atoms, same order)
TRR=data/npt.trr              # trajectory
# molecule itps; residue names in GRO must equal their moleculetype names.
# The SURFACE itp must be LAST (md_pipeline builds its force-field info from the last itp).
ITPS="data/P1_AL.itp data/DEA_AL.itp data/TIP3_AL.itp data/AUNP.itp"
SURFACE=AUNP                  # moleculetype / residue name of the particle

# --- analysis -------------------------------------------------------------------
DADS=0.4                      # nm, an atom is adsorbed within DADS of any surface atom
AREA=                         # nm^2 particle surface for Gamma; empty = estimate from GRO (step 1)
ATOM_RADIUS=0.1442            # nm, outward expansion of the convex hull (Au: a/(2 sqrt 2))

# --- plot -----------------------------------------------------------------------
SPECIES="S1P1=PVP,DEA=DEA,TIP3=water"   # order and legend labels (moleculetype=label)
SMOOTH=1                      # running average window in frames (1 = raw)
