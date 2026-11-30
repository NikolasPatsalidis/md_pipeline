# Settings of the wolf particle + polymer + ligand/solvent workflow. Edit THIS COPY in your
# run folder (local_runs/make_wolf_particle_with_ligand_and_polymer/<run>/), never the one
# in workflows/. Every step script sources it. The defaults are a gold particle with
# PVP chains (CHARMM-GUI) in a diethylamine (DEA)/TIP3 water mixture.

# --- software ----------------------------------------------------------------
MDP_ROOT=                              # repo folder, if md_pipeline is not pip-installed
                                       # (start_run.sh fills it in)
GMX=gmx                                # gmx, gmx_mpi, ...
MDRUN_FLAGS=""                         # extra mdrun flags, e.g. "-ntomp 8"
MAXWARN=0                              # grompp -maxwarn

# --- particle (00a builds it, or bring your own gro/itp) ------------------------
NP_ELEMENT=Au                          # Au or Ag (fcc Wulff shape)
NP_DIAMETER=5.2                        # nm (2 x largest distance from the centre)
NP_NATOMS=                             # atom count for the Wulff construction; set = overrides NP_DIAMETER
PARTICLE=AUNP                          # moleculetype/residue name of the particle (e.g. AGNP for Ag)

# --- molecules: moleculetype names (= residue names in the gro files) -------------
POLYMER=S1P1                           # polymer chain (CHARMM-GUI polymer builder)
LIGAND=DEA                             # ligand (CHARMM-GUI Ligand Reader & Modeler)
SOLVENT=TIP3                           # 3-site water model of CHARMM_FF
SOLVENT_ATOMS="OH2 H1 H2"              # its atom names (gmx solvate writes OW HW1 HW2)
# names used in printouts and the methods text
POLYMER_LABEL=PVP
LIGAND_LABEL=DEA
SOLVENT_LABEL=water
# bulk densities (g/cm^3) for the composition of step 07
POLYMER_DENSITY=1.04
LIGAND_DENSITY=0.7074
SOLVENT_DENSITY=0.99

# --- input files (in <run>/data/; the test data downloads there) -------------------
PARTICLE_GRO=$PARTICLE.gro             # particle coordinates (residue name $PARTICLE), written by 00a
PARTICLE_ITP=$PARTICLE.itp             # particle topology (moleculetype $PARTICLE, atom type $NP_ELEMENT)
POLYMER_GRO=polymer.gro                # one polymer chain, same atom order as POLYMER_ITP
POLYMER_ITP=$POLYMER.itp               # polymer chain topology, CHARMM types
CHARMM_FF=forcefield.itp               # CHARMM forcefield of polymer + solvent, with the $NP_ELEMENT atom type
SOLVENT_ITP=$SOLVENT.itp               # solvent topology (settles)
LIGAND_DIR=charmm-gui-ligand           # CHARMM-GUI Ligand Reader output folder of the ligand; needs
                                       # gromacs/$LIGAND.itp, gromacs/charmm36.itp,
                                       # <ligand lowercase>/<ligand lowercase>.prm, ligandrm.pdb

# --- metal-molecule interactions (step 00b) ---------------------------------------------
SURFACE_INTERACTIONS=fitted            # fitted: atom types split per molecule/environment, metal-X LJ
                                       #         pairs from SURFACE_TABLE (strong local adsorption)
                                       # lb:     plain CHARMM types, metal-X from Lorentz-Berthelot
                                       #         mixing of the metal atom type (no table needed)
SURFACE_TABLE=surface_table.txt        # in data/: group pair sigma(A) epsilon(kcal/mol), groups
                                       # <NP_ELEMENT>/<moleculetype> (or an alias below)
TABLE_ALIASES="water=$SOLVENT PVPm=$POLYMER"   # table group name = moleculetype
METAL_SIGMA=                           # lb only: sigma (nm) and epsilon (kJ/mol) of the metal atom type;
METAL_EPSILON=                         #   empty = keep the values in CHARMM_FF

# --- 01 build ----------------------------------------------------------------
NPOLYMER=162                           # number of polymer chains
BOX0=20.0                              # initial cubic box edge (nm), large and dilute

# --- MD common -----------------------------------------------------------------
DT=0.002                               # ps
NSTLOG=10000
NSTENERGY=10000
NSTCALCENERGY=1000
NSTXOUT=100000                         # trr positions
EM_NSTEPS=5000
EM_FOURIER=0.48                        # coarse PME grid for minimisation only

# --- 02 compression: NPT ---------------------------------------------------------
COMP_NS=50
COMP_T=550
COMP_P=1000

# --- 03 annealing: NPT, T from ANNEAL_T0 to ANNEAL_T1 over ANNEAL_NS ------------
ANNEAL_NS=20
ANNEAL_T0=550
ANNEAL_T1=300
ANNEAL_P=1

# --- 04 equilibration: NPT --------------------------------------------------------
EQUIL_NS=30
EQUIL_T=300
EQUIL_P=1

# --- 05 adsorbed chains ------------------------------------------------------------
DCRITS="0.5 1.0"                       # nm, atom-atom distance polymer-particle; one system per value
BOX_FINAL=13.0                         # cubic box edge (nm) of the selected systems

# --- 06 NVT in the fixed box ----------------------------------------------------------
NVT_NS=10
NVT_T=300

# --- 07 ligand/solvent filling ---------------------------------------------------------
W_LIGAND=0.5                           # ligand weight fraction in the ligand/solvent mixture

# --- 08 NPT ----------------------------------------------------------------------------
NPT_NS=-1                              # -1: runs until stopped (continue with the same script)
NPT_T=300
NPT_P=1
