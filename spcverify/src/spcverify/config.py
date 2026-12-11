"""
Settings for spcverify, read from a TOML file.

Defaults are below; a config.toml (see config.example.toml) overrides any of them.
"""
import copy
import os
import tomllib

DEFAULTS = {
    "paths": {
        "outlook_root": "/NAWIPS/archive/OUTLOOK",
        "nadocast_root": "/spcarch4/model/nadocast_grib2",
        "dataset_root": "~/datasets/spcbench",
        "cwa_file": "~/datasets/spcbench/static/cwa_w_16ap26_1km.parquet",
        "svrdb_dir": "~/datasets/spc_svrdb",
    },
    "verify": {"obs_radii_km": [40, 20], "report_filters": ["none", "spc"]},
    "geometry": {"crs_eq": "EPSG:5070", "crs_out": "EPSG:4326", "grid_m": 1.0, "segmentize_m": 0},
    "nadocast": {
        "levels": [0.0, 1e-4, 1e-3, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.45, 0.60],
        "end_offset_hours": 1,
        "coarsen": 1,
    },
}


def load(path=None):
    """
    Settings as a nested dict: DEFAULTS, overridden by the TOML file at `path` (if given and present).
    Paths are expanded (~ becomes the home folder).
    """
    cfg = copy.deepcopy(DEFAULTS)
    if path and os.path.exists(path):
        with open(path, "rb") as fh:
            user = tomllib.load(fh)
        for section, values in user.items():
            cfg.setdefault(section, {}).update(values)
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = os.path.expanduser(v)
    return cfg
