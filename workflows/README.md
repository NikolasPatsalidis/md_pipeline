# Workflows

Each folder is a self-contained workflow: scripts, settings (`config.sh`), a README, and a
command that downloads its test data. **Workflows are never run here** — they are copied to
`local_runs/` (ignored by git) and run there, so the repository stays clean.

## Run a workflow in 3 commands

From the repository root:

```bash
bash workflows/start_run.sh <workflow_name> my_run      # 1. copy to local_runs/ + download test data
cd local_runs/<workflow_name>/my_run                    # 2. go to the run folder
bash run.sh                                              # 3. run (or the steps in its README)
```

What `start_run.sh` does:

1. copies `workflows/<workflow_name>/` to `local_runs/<workflow_name>/my_run/`
   (run name default: today's date);
2. sets `MDP_ROOT` in the copy's `config.sh` to this repository (only needed if
   `md_pipeline` is not pip-installed);
3. runs `get_test_data.sh` there, which downloads the test data into `data/`
   (the link is in `data_url.txt`; until it is set, put your own files in `data/`).

To run on **your own system**: start a run, put your files in its `data/` folder (or point
`config.sh` to them) and edit `config.sh`. To get newer scripts into an existing run, keeping
its `config.sh`, `data/` and results:
`bash workflows/start_run.sh <workflow_name> my_run --update`.

On a cluster: uncomment the `##SBATCH` lines at the top of the scripts and `sbatch` them.

## Available workflows

| workflow | what it does | engine |
|---|---|---|
| [analyze_ligand_exchange_on_nanoparticle_surface](analyze_ligand_exchange_on_nanoparticle_surface/) | coverage θ, adsorbed amount Γ and adsorbed molecules per species vs time on a nanoparticle | python (md_pipeline) |
| [make_wolf_particle_with_ligand_and_polymer](make_wolf_particle_with_ligand_and_polymer/) | Wulff metal particle + adsorbed polymer layer in a ligand/solvent mixture; fitted or Lorentz–Berthelot metal–molecule interactions | GROMACS + python |

## Add your own workflow

See [CONTRIBUTING.md](../CONTRIBUTING.md). In short: copy
[_template_new_workflow/](_template_new_workflow/) to `workflows/<your_workflow_name>/`, fill
it in, test it with `start_run.sh`, add a line to the table above, and open a pull request.

## Rules for every workflow folder

- **Name:** lowercase words joined by `_`, at most 7 words, starting with a verb
  (`compute_…`, `make_…`, `analyze_…`).
- **Files:** `README.md` (sections as in the template), `config.sh` (all settings),
  `run.sh` or `steps/NN_*.sh`, `python/` helpers, `get_test_data.sh`, `data_url.txt`.
- **No data in git:** no trajectories, coordinates, topologies, pickles or images
  (`.gitignore` blocks them). Test data goes to the shared drive; its link goes in
  `data_url.txt`.
- **Paths relative to the run folder**, outputs in `output/` (or one folder per step).
- `md_pipeline` is imported as a package (`import md_pipeline as mdp`), never by
  inserting a fixed path into `sys.path`.
