"""python -m trident_2_reliability fetch [--variant fp16|int8] [--version X.Y.Z] [--dest DIR] [--force] | path"""
import argparse

from .fetch import cache_dir, fetch_data


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m trident_2_reliability")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download the data artifacts of a release into the cache")
    f.add_argument("--variant", choices=["fp16", "int8"], default="fp16")
    f.add_argument("--version", default=None, help="default: the installed package version")
    f.add_argument("--dest", default=None, help="default: the cache folder")
    f.add_argument("--force", action="store_true", help="download again even if present")
    p = sub.add_parser("path", help="print the cache folder for the installed version")
    p.add_argument("--version", default=None)
    a = ap.parse_args()
    if a.cmd == "fetch":
        print(fetch_data(a.version, a.dest, variant=a.variant, force=a.force))
    else:
        print(cache_dir(a.version))


if __name__ == "__main__":
    main()
