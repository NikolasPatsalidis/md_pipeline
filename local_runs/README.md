# local_runs/

**Every workflow run happens here.** Git ignores everything in this folder except this
README, so you can run, test and produce data without touching the repository.

## How runs get here

Never run a workflow inside `workflows/`. Copy it here first, with the helper script:

```bash
# from the repository root
bash workflows/start_run.sh <workflow_name> [run_name]
# e.g.
bash workflows/start_run.sh segmental_dynamics_of_bulk_polymer test1
```

This creates `local_runs/<workflow_name>/<run_name>/` (default run name: today's date),
copies the workflow into it and downloads its test data into `data/`.
Then `cd` there and follow the printed command (or the workflow's README).

Manual alternative:

```bash
mkdir -p local_runs/<workflow_name>
cp -r workflows/<workflow_name> local_runs/<workflow_name>/<run_name>
cd local_runs/<workflow_name>/<run_name>
bash get_test_data.sh
```

## Example layout

```
local_runs/
  segmental_dynamics_of_bulk_polymer/
    test1/          <- copy of the workflow + data/ + output/
    2026-12-01/
  make_wolf_particle_with_ligand_and_polymer/
    au5nm_pvp_dea/
```

To use your own system instead of the test data, put your files in the run's `data/`
folder (or change the paths in its `config.sh` / top of `run.py`).
