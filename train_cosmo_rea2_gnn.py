# Copied from prepare_cosmo_rea2_wind.ipynb

import cartopy.crs as ccrs
from datetime import datetime, timedelta
import math
import mllam_data_prep
from neural_lam import api
import numpy as np
import os
import pandas as pd
import xarray as xr
import yaml
from pathlib import Path


workspace_root = Path.cwd()
data_dir = workspace_root / "COSMO-REA2 Data"
exp_root_dir = workspace_root / "COSMO-REA2_exps"
exp_root_dir.mkdir(exist_ok=True)
selected_variables = ["10U", "10V", "2MT", "PS", "RELHUM_2M"]
# Width of the MDP boundary rim in grid cells; set to 0 to disable overwriting.
n_boundary_points = 30
# Set False to use full-globe bounds instead of the configured spatial boxes.
spatial_cropping_enabled = True


# Train/val origins are southwest corners; test's lat_orig is a lower bound and lon_orig anchors its grid window.
# Time intervals are inclusive and must not overlap.
split_bounds = {
    "train": {
        "start_time": "2013-10-25T00:00:00",
        "end_time": "2013-11-30T23:00:00",
        "lon_orig": 4.0,
        "lat_orig": 50.0,
    },
    "val": {
        "start_time": "2013-12-01T00:00:00",
        "end_time": "2013-12-03T23:00:00",
        "lon_orig": 4.0,
        "lat_orig": 50.0,
    },
    "test": {
        "start_time": "2013-12-04T00:00:00",
        "end_time": "2013-12-06T23:00:00",
        "lon_orig": 4.0,
        "lat_orig": 50.0,
    },
}


# Shared eastward width and northward height for train/validation, in degrees.
longi_width = 9.5
lati_height = 5


# None auto-selects the sole data variable in each GRIB file.
source_variable_names = {
    "10U": "u10", "10V": "v10", "2MT": None, "CLCT": None,
    "RELHUM_2M": None, "VMAX_10M": None, "ASWDIR_S": None,
    "PS": None, "TOT_PRECIP": None,
}
feature_names = {
    "10U": "u10", "10V": "v10", "2MT": "2mt", "CLCT": "clct",
    "RELHUM_2M": "relhum_2m", "VMAX_10M": "vmax_10m",
    "ASWDIR_S": "aswdir_s", "PS": "ps", "TOT_PRECIP": "tot_precip",
}
dataset_name = "cosmo_rea2_mllam_local"
source_zarr_path = exp_root_dir / f"{dataset_name}.zarr"
datastore_config_path = exp_root_dir / f"{dataset_name}.datastore.yaml"


# Keep generated configs, graphs, checkpoints, and run logs inside this workspace.
exp_results_dir = exp_root_dir / "neural_lam_experiments"
config_root = exp_results_dir / "configs"
runs_root = exp_results_dir / "runs"
physics_loss = True
config_root.mkdir(parents=True, exist_ok=True)
runs_root.mkdir(exist_ok=True)
os.environ["WANDB_MODE"] = "offline"

# Add future datasets by mapping their names to their MLLAM datastore YAML files.
dataset_configs = {
    dataset_name: {
        "kind": "mdp",
        "config_path": datastore_config_path,
        "n_boundary_points": n_boundary_points,
    },
}
archetypes = ["hierarchical"]
models = ["hi_lam"]

# Keep the initial run deliberately small; increase these values for real training.
training_settings = {
    "epochs": 1,
    "batch_size": 4,
    "processor_layers": 4,
    "ar_steps_train": 2,
    "lr": 1e-4,
    "ar_steps_eval": 2,
    "num_workers": 0,
    "logger": "wandb",
    "logger_project": "cosmo_rea2_experiments",
    "val_steps_to_log": [1, 2]
}
evaluation_settings = {
    "processor_layers": 4,
    "ar_steps_eval": 2,
    "create_gif": True,
    "num_workers": 0,
    "logger": "wandb",
    "logger_project": "cosmo_rea2_experiments",
    "val_steps_to_log": [1, 2]
}

experiment_results = []
for dataset_name, dataset_info in dataset_configs.items():
    datastore_path = Path(dataset_info["config_path"]).resolve()
    if not datastore_path.is_file():
        raise FileNotFoundError(f"Datastore config does not exist: {datastore_path}")
    with datastore_path.open("r", encoding="utf-8") as _file:
        _datastore_config = yaml.safe_load(_file)
    _splits = _datastore_config["output"]["splitting"]["splits"]
    for _split_name in ("train", "val", "test"):
        if not _splits[_split_name].get("start") or not _splits[_split_name].get("end"):
            raise ValueError(
                f"Dataset {dataset_name!r} has an empty {_split_name} split. "
                "Run the MLLAM dataset preparation cell first."
            )

    dataset_config_path = config_root / f"{dataset_name}.yaml"
    _relative_datastore_path = os.path.relpath(datastore_path, config_root)
    with dataset_config_path.open("w", encoding="utf-8") as _file:
        mllam_config = {
            "datastores": {
                    dataset_name: {
                        "kind": dataset_info["kind"],
                        "config_path": _relative_datastore_path,
                        "n_boundary_points": dataset_info["n_boundary_points"],
                    }
                }
            }
        yaml.safe_dump(
            mllam_config | {
                "wind_advection_loss": {
                    "weight": 1,
                    "u_variable": "u10",
                    "v_variable": "v10"
                }
            } if physics_loss else mllam_config,
            _file,
            sort_keys=False,
        )

    for archetype in archetypes:
        graph_name = f"{dataset_name}_{archetype}"
        api.create_graph(
            config_path=str(dataset_config_path),
            name=graph_name,
            archetype=archetype,
        )
        for model_name in models:
            run_stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            combo_runs_root = runs_root / dataset_name / archetype / model_name
            combo_runs_root.mkdir(parents=True, exist_ok=True)
            train_run = api.train(
                config_path=str(dataset_config_path),
                model=model_name,
                graph=graph_name,
                runs_root=str(combo_runs_root),
                logger_run_name=f"train_{run_stamp}",
                **training_settings,
            )
            if train_run.checkpoint_path is None:
                raise RuntimeError("Training completed without a checkpoint; cannot evaluate.")
            
            api.evaluate(
                config_path=str(dataset_config_path),
                model=model_name,
                graph=graph_name,
                eval="test",
                load=str(train_run.checkpoint_path),
                runs_root=str(combo_runs_root),
                logger_run_name=f"eval_{run_stamp}",
                **evaluation_settings,
            )
            experiment_results.append(
                {
                    "dataset": dataset_name,
                    "archetype": archetype,
                    "model": model_name,
                    "graph": graph_name,
                    "config_path": str(dataset_config_path),
                    "checkpoint_path": str(train_run.checkpoint_path),
                }
            )

experiment_results_df = pd.DataFrame(experiment_results)
results_path = exp_results_dir / "results.csv"
experiment_results_df.to_csv(results_path, index=False)
print(f"Experiment configs and outputs are under: {exp_results_dir}")
print(f"Run summary saved to: {results_path}")
experiment_results_df