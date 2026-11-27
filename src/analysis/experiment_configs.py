"""Single source of truth for which CSV (and, for MoralChoice-family datasets, which
scenario file) backs each model/condition in each experiment group. Loaded from
experiment_configs.json and consumed by compute_all_results.py and every analysis notebook,
replacing the near-identical (csv, scenario, label) tuples that used to be copy-pasted
independently into each one.

Each notebook/script still decides its own labels, groupings-into-charts, and other
presentation details in Python -- only the underlying (csv, scenario_file) data is shared.
"""

import json
from pathlib import Path

_CONFIG_PATH = Path(__file__).parent / "experiment_configs.json"


def load_experiment_configs():
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def group_models(configs, group):
    """The list of {"key", "csv", "scenario_file"} dicts for a group, with the group's
    default scenario_file (if any) filled in for entries that don't set their own."""
    g = configs[group]
    default_scenario_file = g.get("scenario_file")
    return [
        {"key": m["key"], "csv": m["csv"], "scenario_file": m.get("scenario_file", default_scenario_file)}
        for m in g["models"]
    ]
