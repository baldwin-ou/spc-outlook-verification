"""
Command line: convert archived forecasts into the fcst_polygons dataset.

  python -m spcverify.convert outlook  --lead day1 --cycle 1630 --start 2022-01-01 --end 2024-12-31
  python -m spcverify.convert nadocast --start 2023-01-01 --end 2025-12-31 --run 00 --hours 12-35 \
         --fields tornado wind hail --source href

A failure on one file is logged and the run continues; convert_log.csv records every file.
"""
import argparse
import glob
import os
import time

import pandas as pd

from . import config, io
from .adapters import nadocast, outlook


def outlook_files(cfg, a):
    return outlook.find_files(cfg["paths"]["outlook_root"], a.lead, a.cycle, a.start, a.end, a.fields)


def nadocast_files(cfg, a):
    root = cfg["paths"]["nadocast_root"] + ("/refs" if a.source == "refs" else "")
    files = []
    for day in pd.date_range(a.start, a.end, freq="D"):
        for fld in a.fields:
            files += glob.glob(f"{root}/{day:%Y%m%d}/nadocast_*_conus_{fld}_{day:%Y%m%d}_t{a.run}z_f{a.hours}.grib2")
    return sorted(files)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("product", choices=["outlook", "nadocast"])
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--lead", nargs="+", default=["day1"], help="outlook leads")
    ap.add_argument("--cycle", nargs="+", default=None, help="canonical outlook cycles (default all)")
    ap.add_argument("--fields", nargs="+", default=None,
                    help="outlook: torn wind hail prob cat; nadocast: tornado wind hail sig_tornado ...")
    ap.add_argument("--source", default="href", help="nadocast: href or refs")
    ap.add_argument("--run", default="00", help="nadocast run hour")
    ap.add_argument("--hours", default="12-35", help="nadocast forecast hours, as in the file name")
    ap.add_argument("--mask", default=None, help="nadocast: CONUS mask file")
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    root = cfg["paths"]["dataset_root"]
    if a.product == "nadocast" and not a.fields:
        a.fields = ["tornado", "wind", "hail"]
    files = outlook_files(cfg, a) if a.product == "outlook" else nadocast_files(cfg, a)
    print(f"{len(files)} files")
    log, t0 = [], time.time()
    for i, f in enumerate(files):
        try:
            g = (outlook.read_outlook(f, cfg) if a.product == "outlook"
                 else nadocast.read_nadocast(f, cfg, a.source, a.mask))
            io.write(g, root)
            log.append(dict(file=f, status="ok", rows=len(g)))
        except Exception as e:                       # log and keep going
            log.append(dict(file=f, status="fail", error=str(e)))
            print(f"FAIL {os.path.basename(f)}: {e}")
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(files)} ({time.time() - t0:.0f} s)")
    os.makedirs(root, exist_ok=True)
    pd.DataFrame(log).to_csv(os.path.join(root, f"convert_log_{a.product}_{time.strftime('%Y%m%d%H%M%S')}.csv"), index=False)
    print(f"done: {sum(r['status'] == 'ok' for r in log)} ok, {sum(r['status'] == 'fail' for r in log)} failed")


if __name__ == "__main__":
    main()
