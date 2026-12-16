#!/usr/bin/env python3
"""Generate every artifact the website needs: the reliability lookup tables and the serve-time index.

    python scripts/export_reliability_index.py --config export_config.json
    python scripts/export_reliability_index.py --config export_config.json --only lookup --scores-cache cache/ --out data/

Inputs (see export_config.example.json and the README): per cross-validation sweep ("regime") the out-of-fold errors and one CLS
table per fold, plus the final model's CLS table for the index. Re-run it whenever the model, the CLS tables, the OOF errors or the
score / rule settings change; the lookup tables are only valid for the score they were built with.

``--only lookup`` rebuilds just the decile tables (reads the fold CLS files; ``--scores-cache`` makes re-runs with new rule limits
instant), ``--only index`` rebuilds just the keys / embeddings. Works from a plain checkout without installing the package.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trident_2_reliability.export import load_config, run_export


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="JSON config (see export_config.example.json)")
    ap.add_argument("--base-dir", help="folder that relative paths in the config are resolved against (default: the config's folder)")
    ap.add_argument("--out", help="output folder (default: config out_dir, relative to the base dir)")
    ap.add_argument("--only", choices=["all", "lookup", "index"], default="all")
    ap.add_argument("--debug", action="store_true", help="use only fold 1 (quick test); overrides the config for every regime")
    ap.add_argument("--scores-cache", help="folder for per-fold validation score caches (parquet)")
    ap.add_argument("--no-int8", action="store_true", help="do not write the int8 copy of the index")
    a = ap.parse_args()

    cfg, cfg_dir = load_config(a.config)
    base = Path(a.base_dir).resolve() if a.base_dir else cfg_dir
    out = Path(a.out) if a.out else (base / cfg.get("out_dir", "data"))
    cache = Path(a.scores_cache) if a.scores_cache else (base / cfg["scores_cache"] if cfg.get("scores_cache") else None)
    run_export(cfg, base, out, only=a.only, debug=a.debug, cache_dir=cache,
               write_int8=not a.no_int8 and cfg.get("index", {}).get("write_int8", True))


if __name__ == "__main__":
    main()
