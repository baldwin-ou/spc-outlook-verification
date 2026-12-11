"""
One-time preparation of static inputs.

  python -m spcverify.prep cwa --shapefile ~/datasets/w_16ap26/w_16ap26.shp
     writes the simplified CWA file to the cwa_file path in config.toml
"""
import argparse
import os

from . import config, static


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cwa"])
    ap.add_argument("--config", default="config.toml")
    ap.add_argument("--shapefile", required=True)
    ap.add_argument("--simplify-m", type=float, default=1000.0)
    a = ap.parse_args(argv)
    cfg = config.load(a.config)
    out = cfg["paths"]["cwa_file"]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    c = static.prepare_cwa(a.shapefile, out, a.simplify_m, crs_eq=cfg["geometry"]["crs_eq"])
    print(f"{len(c)} CWAs written to {out}")


if __name__ == "__main__":
    main()
