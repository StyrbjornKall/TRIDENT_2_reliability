"""Download the data artifacts of a release into a local cache (like ``from_pretrained`` in Hugging Face).

    path = fetch_data()                       # artifacts for this package version -> ~/.cache/trident_2_reliability/<version>/
    ReliabilityService.load()                 # does the same when no data_dir is given

Cache location: ``dest`` argument, else ``$TRIDENT_2_RELIABILITY_DATA``, else ``$XDG_CACHE_HOME/trident_2_reliability`` (``~/.cache/trident_2_reliability``),
in a sub-folder per version. Files that are already there are not downloaded again. Standard library only.
"""
from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path

from .index import FP16_FILE, INT8_FILE, KEYS_FILE

REPO = "StyrbjornKall/TRIDENT_2_reliability"          # GitHub owner/repo that hosts the releases
BASE_URL = os.environ.get("TRIDENT_2_RELIABILITY_BASE_URL", "https://github.com/{repo}/releases/download/v{version}")
LOOKUP_FILE = "reliability_lookup.json"
MANIFEST_FILE = "reliability_manifest.json"


def cache_dir(version: str | None = None) -> Path:
    from . import __version__
    root = os.environ.get("TRIDENT_2_RELIABILITY_DATA")
    base = Path(root) if root else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "trident_2_reliability"
    return base / (version or __version__)


def _files(variant: str) -> list[str]:
    if variant not in ("int8", "fp16"):
        raise ValueError("variant must be 'fp16' (320 MB, default) or 'int8' (140 MB)")
    return [LOOKUP_FILE, MANIFEST_FILE, KEYS_FILE, INT8_FILE if variant == "int8" else FP16_FILE]


def _download(url: str, target: Path) -> None:
    tmp = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while chunk := r.read(1 << 20):
            f.write(chunk); done += len(chunk)
            if total:
                print(f"\r  {target.name}: {done / 1e6:.0f}/{total / 1e6:.0f} MB", end="", file=sys.stderr, flush=True)
        if total and done != total:
            raise OSError(f"incomplete download of {url} ({done} of {total} bytes)")
    print(file=sys.stderr)
    tmp.replace(target)             # only a complete file ever gets its final name


def fetch_data(version: str | None = None, dest=None, *, variant: str = "fp16", force: bool = False) -> Path:
    """Make sure the artifacts of ``version`` (default: this package's version) are on disk; return the folder.

    variant: 'fp16' (default; the matrix the index was built from) or 'int8' (smaller, 140 MB).
    """
    from . import __version__
    version = version or __version__
    out = Path(dest) if dest else cache_dir(version)
    out.mkdir(parents=True, exist_ok=True)
    for name in _files(variant):
        target = out / name
        if target.exists() and not force:
            continue
        url = f"{BASE_URL.format(repo=REPO, version=version)}/{name}"
        print(f"Downloading {url}", file=sys.stderr)
        try:
            _download(url, target)
        except Exception as e:
            raise RuntimeError(f"could not download {name} for version {version} from {url}: {e}. "
                               f"Download the release assets manually and pass the folder to ReliabilityService.load(data_dir).") from e
    return out
