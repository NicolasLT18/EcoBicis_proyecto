"""Load `config.yaml` into a plain dict, resolving data paths against the repo root."""

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data = cfg.get("data", {})
    for key in ("stations_file", "gbfs_file"):
        if key in data:
            data[key] = REPO_ROOT / data[key]
    if "trip_files" in data:
        data["trip_files"] = [REPO_ROOT / p for p in data["trip_files"]]
    return cfg
