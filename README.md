# trident_2_reliability

## A python package for assessing the reliability of predictions from the TRIDENT-2 chemical toxicity model

The repo contains everything needed to:

1. build the lookup tables and search index from CLS embeddings + out-of-fold (OOF) errors,
2. create score decile tables that may be used to inform users about potential errors associated with predictions
3. serve a **Prediction reliability** html card (Higher / Moderate / Lower / No estimate) for predictions.

## Install

Install a tagged release straight from the git repository (use the tag of the release you want):

```bash
# uv (adds it to your project's pyproject.toml and lock file)
uv add "TRIDENT_2_reliability @ git+https://github.com/StyrbjornKall/TRIDENT_2_reliability.git@v1.0.0"
uv add "TRIDENT_2_reliability[rdkit] @ git+https://github.com/StyrbjornKall/TRIDENT_2_reliability.git@v1.0.0"     # with rdkit for canonical_smiles()

# pip
pip install "TRIDENT_2_reliability @ git+https://github.com/StyrbjornKall/TRIDENT_2_reliability.git@v1.0.0"
pip install "TRIDENT_2_reliability[rdkit] @ git+https://github.com/StyrbjornKall/TRIDENT_2_reliability.git@v1.0.0"
```

In a `requirements.txt` or `pyproject.toml` dependency list, use the same string:
`TRIDENT_2_reliability @ git+https://github.com/StyrbjornKall/TRIDENT_2_reliability.git@v1.0.0`. Always pin a tag so that the code and
the data artifacts you deploy belong together. Requires Python 3.10 to 3.13 (the range with rdkit wheels). The `[rdkit]` extra installs `rdkit==2022.03.5` on Python 3.10 (the version with 3.10 wheels) and the latest `rdkit` on 3.11 to 3.13; canonical SMILES can differ slightly between rdkit versions, so rebuild or compare if it matters. For private repositories use an SSH URL
(`git+ssh://git@github.com/StyrbjornKall/TRIDENT_2_reliability.git@v1.0.0`) or a token. To install a release wheel instead (see below):
`pip install trident_2_reliability-1.0.0-py3-none-any.whl`.

### Data artifacts: automatic download

The package contains code only. The data artifacts (lookup tables and search index) are attached to the GitHub release with the same tag
and are downloaded **the first time you need them**, much like `AutoModel.from_pretrained` in Hugging Face: `pip`/`uv` install no data,
the first call fetches it into a cache folder, and later calls reuse it.

```python
from trident_2_reliability import ReliabilityService
svc = ReliabilityService.load()          # no folder: uses the cache, downloads the artifacts of this package version if missing
```

- **What is downloaded**: `reliability_lookup.json`, `reliability_manifest.json`, `reliability_index_keys.parquet` and the **float16** index
  (`reliability_index_L6_fp16.npy`), about 330 MB in total. Use `variant="int8"` for the 140 MB quantised matrix instead (slightly less exact).
- **Where**: `~/.cache/trident_2_reliability/<version>/` (or `$XDG_CACHE_HOME/trident_2_reliability/<version>/`). Set `TRIDENT_2_RELIABILITY_DATA` to use another
  base folder, e.g. a mounted volume in a container. Each package version has its own folder, so code and data always match.
- **Pre-download** (recommended in a Docker build or CI step, so the first request is not slow and the server needs no internet at run time):

  ```bash
  python -m trident_2_reliability fetch                       # artifacts for the installed version, fp16
  python -m trident_2_reliability fetch --variant int8        # the smaller int8 index instead
  python -m trident_2_reliability fetch --dest /data/rk       # somewhere else (then ReliabilityService.load("/data/rk"))
  python -m trident_2_reliability fetch --force               # download again
  python -m trident_2_reliability path                        # print the cache folder
  ```

  The same from Python: `from trident_2_reliability import fetch_data; fetch_data(variant="fp16")` returns the folder.
- **Offline / air-gapped**: download the release assets by hand into a folder and use `ReliabilityService.load("that/folder")`.
  With an explicit folder nothing is ever downloaded.
- Downloads are written to a `.part` file and renamed when complete, so an interrupted download is never mistaken for a finished one.
  The first call needs internet access to github.com (the repository and its releases are public).

## Quick start

```bash
export PYTHONPATH=src
python -m trident_2_reliability.synthetic --out /tmp/rk_demo                    # synthetic data + config
python scripts/export_reliability_index.py --config /tmp/rk_demo/export_config.json
python -m unittest discover -s tests

# real data (CPU is fine; the validation scoring of 2 sweeps x 10 folds is the slow part)
python scripts/export_reliability_index.py --config export_config.trident2.json
python scripts/export_reliability_index.py --config export_config.trident2.json --only lookup    # tables only
python scripts/export_reliability_index.py --config export_config.trident2.json --only index     # index only
```

Options: `--debug` (fold 1 only), `--scores-cache DIR` (per-fold scores are cached, keyed by score config + input file stats,
so changing only the *rule* — tiers or shares — reruns in seconds), `--no-int8`, `--out`.

### Outputs (`data/`)

| File | Content |
|---|---|
| `reliability_lookup.json` | decile tables per regime × endpoint (n, mean, median, p25, p75, shares within/mid/beyond, reliability). **Serving needs this.** |
| `reliability_heldout.csv` | leave-one-fold-out check: does each reliability level hold on unseen folds? |
| `reliability_index_keys.parquet`, `reliability_index_L6_fp16.npy` (`..._int8.npz`) | search index of the final model: one L2-normalised layer-6 CLS per (canonical SMILES, effect, species) + OOF errors per endpoint and regime |
| `reliability_manifest.json` | build settings, the serve-time algorithm, validation numbers, caveats |

## Main entrypoint

There are two, one per phase:

| Phase | Entrypoint | Runs | Needs |
|---|---|---|---|
| **Build** (offline, when the model or data changes) | `scripts/export_reliability_index.py --config ...` | once | fold CLS files, OOF predictions, final-model CLS file (paths in the config) |
| **Serve** (anywhere that answers queries) | `ReliabilityService.load(data_dir).assess(...)` | per query | the `data/` artifacts, `numpy`, `pandas`, `pyarrow` |

**Deploying it.** Copy `src/trident_2_reliability/` and the three artifact files (`reliability_lookup.json`,
`reliability_index_keys.parquet` and one of `reliability_index_L6_fp16.npy` / `..._int8.npz`) to the host; `pip install` the
folder or put `src` on `PYTHONPATH`. No GPU or torch is needed and the package never calls the model.
`ReliabilityService.load` reads the index into memory once (about 217k x 768 float32 after loading; the int8 file is smaller on disk), so create the
service once at start-up and reuse it. `load` also builds the per-endpoint search pools (`warm=True`, the default): about 8 s and
0.8 GB extra memory per regime, so about 2.3 GB in total with the index (0.7 GB), which is what makes queries fast (without it every query would copy a ~0.5 GB
matrix). Use `load(warm=False)` to skip that; the pools are then built lazily on first use. After warm-up `assess` only reads the service, so one
instance can serve concurrent requests.

**What the caller must supply** (the package does not compute these):
1. `cls_vector`: the layer-6 CLS embedding of the query from the **same final Trident-2 model that the index was built from**,
   produced the way the index embeddings were (eval mode, no augmentation, the same precision).
2. `smiles`: the canonical SMILES (`canonical_smiles(...)`, needs rdkit; stereochemistry removed). The index only knows the
   canonical form, so a non-canonical string is treated as a new chemical.
3. `effect` (e.g. `"MOR"`) and `taxid` (NCBI species id, string or int-like).

What comes back is a plain dict (`payload`): one entry per endpoint with Higher / Moderate / Lower / No estimate. Use it as is, or
pass it to `render_card_html` for an HTML block. Serialising it (e.g. `json.dumps`) is up to the host application; the
payload can contain NaN in sparse decile statistics, which strict JSON encoders reject, so convert those if your API requires it.

## Serving (website)

```python
import json

from trident_2_reliability import ReliabilityService, render_card_html
from trident_2_reliability.data_io import canonical_smiles

svc = ReliabilityService.load()                  # once at start-up (cached release artifacts; or load("data") for a local folder)
# per request: canonicalise SMILES (rdkit, isomericSmiles=False), embed with the FINAL model, take the layer-6 CLS
payload = svc.assess(
   cls_vector, 
   smiles=canonical_smiles(raw_smiles),
   effect="MOR",
   taxid="7955",
   endpoints=["EC50", "NOEC"],
   title="Chemical X",
   subtitle="Danio rerio, mortality"
)
html = render_card_html(payload)                         # payload is a plain dict; serialising it is the host's job

import streamlit as st
st.markdown(html, unsafe_allow_html=True)                # or st.html(html)
```
The HTML is inline-styled only (no `<style>`, classes, newlines or indentation), so Streamlit's markdown does not
break it. `render_card_html` and `build_card_payload` need no numpy and can be used alone. A query takes about 10 ms on CPU with all four endpoints once the service is warm (measured on the real index, 8 BLAS threads, shared machine;
one cosine search per endpoint against the cached pools).

### Many predictions at once

```python
payloads = svc.assess_batch(
    cls_matrix,                          # (n, 768): one layer-6 CLS vector per prediction
    smiles=list_of_canonical_smiles,     # one value per query, or a single value for all
    effect=list_of_effects,              # same for taxid, species_group, regime, title, subtitle, exclude
    taxid=list_of_taxids,
)                                        # -> list of n payloads, the same dicts `assess` returns
```

`assess_batch` gives the same answers as a loop of `assess` calls (equal to float32 rounding) and handles queries of both regimes in one call.
Measured on the real index: about 11 ms per prediction (1000 predictions in 11 s, so 10,000 in about 2 minutes), against about 8 s per
prediction before the pools were cached. Queries are searched in blocks of `block=16` against the cached pools; the default was the fastest
tried, and much larger blocks (256) were about 4x slower per query because the similarity matrices no longer fit in CPU cache.
For several processes, give each one its own service (each holds its own copy of the pools) or use threads; set `OMP_NUM_THREADS` to the
cores you want the matrix products to use.

Card payload: `schema="reliability_card/1"`, `title`, `subtitle`, `definitions`, and one entry per endpoint with
`reliability` (Higher/Moderate/Lower/No estimate), `statement`, `score`, `decile`, `deciles` (the full table),
`reported` (median experimental value of this exact group from the training data, with unit and number of
measurements; sources whose values must not be shown are left out), `exact_match` (`error_log10`: held-out error of this exact group, `train_error_log10`: the final model's own error on it, `n_measurements`; null when the group is not in the training data), `experimental_data` (bool: the exact group is in the training data for this endpoint; the card then shows a blue **Experimental data available** badge), `check_source` (bool: see below) and, for "No estimate", `reason` (`no_comparable_neighbours` | `no_table`).

### Algorithm (also in the manifest)

1. Regime: `interpolation` if the canonical SMILES is in the index, else `unseen_chemical`.
2. Cosine search over index rows that have an OOF error for the endpoint; **score = mean OOF error of the 50
   nearest, weighted by 1/max(1−cos, 0.003)²** (higher = less reliable). If the query's own group is in the index it is one
   of the neighbours; the floor caps its weight so that it counts a lot but does not replace the average.
3. Score → decile (equal-count, per regime × endpoint) → reliability: **Higher** if ≥ 80 % of that decile's validation
   predictions were within 5×, **Lower** if < 50 %, else **Moderate**; first-crossing guard keeps it monotone.
4. The card shows the decile's own shares, unrounded (within 5× / 5–50× / beyond 50×), median, IQR and mean.
   Statements are descriptive ("similar earlier predictions were …"), not calibrated probabilities.

Controls: `ScoreConfig(kind, k, setting, distance_floor=0.003)`, `RuleConfig(low_fold_change_error_threshold=5, high_fold_change_error_threshold=50, high_min_share=.8, low_max_share=.5, errors, min_fit)`.

### The query's own group

If the queried (SMILES, effect, species) group is in the index, it is found as the top neighbour (cosine 1) and takes part in
the score with its weight capped by `distance_floor`. In validation a query's own group was never in the pool, so this case is
not validated directly; validation of queries whose nearest neighbour is very close (cosine ≥ 0.995) shows the tables hold
(slightly conservative), and a floor of 0.003 did not reduce how well the score ranks errors. The card also shows the group's
own held-out error (`exact_match.error_log10`). That error comes from a fold model that never saw the measurement, so it is
pessimistic for the served model, which was trained on it.

For such a group the index also holds `train_err_<endpoint>`: the median absolute error (log10) of the **final** model on the group's
own training measurements (all sources, including RTECS, whereas the displayed experimental median excludes RTECS). It is built from
`index.final_results` in the export config. The card then shows the blue badge and how well the model reproduces the experimental
data. The reliability scores and lookup tables are not changed by this. If the reliability is **Lower** while the final model's error
is within the first tier (5x), `check_source` is true and the card adds a warning: the prediction agrees with the experimental data,
but the reliability still says Lower, so the original source of that data may be worth checking (the model may have fit an
incorrect value). Moderate and Higher never trigger it.

## Releasing a new version

Versions are git tags (`vMAJOR.MINOR.PATCH`). The code version and the data artifacts are released together: if the model,
the data or the score changes, rebuild the artifacts first (below) and release them with the new version.

1. **Rebuild the artifacts** if the model, training data or score/rule settings changed
   (`python scripts/export_reliability_index.py --config <your config>`, see [Quick start](#quick-start)). Skip this for a pure code release.
2. **Bump the version** in `src/trident_2_reliability/__init__.py` (`__version__ = ...`); `pyproject.toml` reads it from there.
   Use a minor/major bump when the card payload or the artifact format changes, a patch bump otherwise.
3. **Test** locally: `uv run python -m unittest discover -s tests`. It must pass.
4. **Commit and tag**:
   ```bash
   git commit -am "Release 1.1.0"
   git tag -a v1.1.0 -m "trident_2_reliability 1.1.0"
   git push origin main --tags
   ```
5. **CI publishes the code**: the `release` workflow (`.github/workflows/release.yml`) runs the tests, checks that the tag equals
   `__version__`, builds the wheel and sdist with `uv build`, and creates the GitHub release with both attached.
6. **Attach the data artifacts** (local step; CI has no access to the inputs). Users' installs download exactly these files, so the names
   must stay as below and the release must be named `v<__version__>`:
   ```bash
   gh release upload v1.1.0 data/reliability_lookup.json data/reliability_manifest.json data/reliability_index_keys.parquet \
       data/reliability_index_L6_fp16.npy data/reliability_index_L6_int8.npz
   # replace an asset: add --clobber.  Or drag the files onto the release page (Edit release) on github.com
   ```
   The data files are ignored by git on purpose (large), so release assets are where consumers get them.
   Before uploading, check that the artifacts contain no values you are not allowed to show, since the repo and release are public
   (`experimental_median_*` must exclude proprietary sources such as RTECS; see `PROPRIETARY` in `export.py`).

Consumers upgrade by changing the tag in their dependency string and downloading the matching artifacts.

## Inputs produced elsewhere (building the artifacts)

Only needed to **rebuild** the artifacts (release step 1); serving and installing the package need none of this. The build consumes outputs
of the TRIDENT-2 cross-validation and final-model training, which are produced outside this package and are **not in git** (`inputs/` is
git-ignored; about 24 GB). The training code is not part of this repository either. Put the files here, as `export_config.trident2.json` expects:

```
inputs/
  preprocessed_tox_data_SK_2026-04-17.pkl.zip      training data
  training_provenance.parquet                      source database per training row (scripts/build_training_provenance.py)
  cross_val_results_and_models/
    5t6p16fo/                                      cross-validation sweep for the "interpolation" regime
      5t6p16fo_val_data_epoch_70_results_no_CLS.pkl                OOF predictions and errors, all folds
      5t6p16fo_fold_{1..10}_epoch_70_trainval_CLS_embeddings.pkl.zip   each fold model's CLS embeddings
      5t6p16fo_config.json, models/                                sweep settings and fold checkpoints (not read by the build)
    xducz3jh/                                      same, for the "unseen_chemical" regime
    final_model_cn510alz/
      results/cn510alz_final_model_epoch_70_all_CLS_embeddings.pkl.zip   final model CLS embeddings (the served index)
      models/, sweep_config.json, logs/            final-model checkpoints and settings (not read by the build)
```

- **Provenance of the released artifacts**: sweeps `5t6p16fo` (interpolation) and `xducz3jh` (unseen chemical), final model `cn510alz`,
  all at checkpoint `epoch_70` (also recorded in the `model` block of the manifest). A different checkpoint (e.g. the final epoch 99) gives a
  different embedding space, so the index and lookup must then be rebuilt from matching fold and final-model files.
- **Pairing matters**: the lookup tables are calibrated on the fold models' embedding spaces and served against the final model's index.
  Never mix files from different sweeps or checkpoints.
- **Fold scores are cached** in `.cache/` (git-ignored, set by `scores_cache` in the config). With the cache present, changing only the rule
  rebuilds in seconds; without it the validation scoring is recomputed from the fold embeddings (the slow step).
- To reproduce from scratch, the cross-validation and final-model training must be rerun in the TRIDENT-2 training repository; their outputs then
  go into the layout above. Paths in the config are relative to the config file, so a different location only needs a config edit.

## Layout

```
src/trident_2_reliability/
  config.py      ScoreConfig, RuleConfig (all tunable knobs), constants
  data_io.py     load OOF error tables and CLS tables (column mapping, species filter, `canonical_smiles`)
  neighbours.py  cosine neighbour search + neighbour score        <- reused at website inference
  reliability.py decile tables, Higher/Moderate/Lower rule, lookup JSON (ReliabilityTables)
  validation.py  scores every OOF measurement with the fold models' own embedding spaces
  index.py       ReliabilityIndex: the final-model search index (load, neighbours, score)
  card.py        build_card_payload (-> plain dict) and render_card_html (payload -> HTML string)
  service.py     ReliabilityService.assess() / assess_batch(): index + lookup + card, the one call the website needs
  export.py      build-time: lookup tables + index files + manifest
  synthetic.py   synthetic TRIDENT-2-shaped dataset for demos and tests
scripts/export_reliability_index.py   CLI for export.py
scripts/build_training_provenance.py  attaches the source database to every training row (input of the experimental values)
inputs/                               NOT in git: preprocessed training data (.pkl.zip) and training_provenance.parquet (build input only)
export_config.trident2.json           config for this repo's results (real paths)
export_config.example.json            generic template
tests/                                 python -m unittest discover -s tests   (stdlib only)
data/                                  generated artifacts (see below)
```

## Data contracts
**OOF table** (`columns.oof` remaps names): `SMILES, effect, NCBI_rank_species, endpoint, absolute_error (log10),
foldid`, optional `internal_id, species_group_corrected`. `<>` wrappers are stripped. Rows without a true species id
(missing, or with a `_` in the id) are discarded. Note that genus/family ids are plain numbers, so filter the CLS files to species rank upstream.
**CLS table per fold** (`columns.cls`): `SMILES, effect, NCBI_rank_species, set ('train'|'val'), fold_id,
CLS_embeddings`. If your CLS files name the species column differently, map it with `columns.cls.taxid` in the config. Each fold's val queries are only compared with the same fold's train embeddings.
**Final-model CLS** (`index.final_cls`): same without `set`/`fold_id`. Index results additionally need
`SMILES_Canonical_RDKit` and the lineage columns `NCBI_rank_*` (optional, for group-based displays).
**Final-model results** (`index.final_results`, optional): the results file of the final model on its own training data (same columns as the OOF files, `absolute_error` = training error). Without it the index has no `train_err_*` and no card shows the experimental-data badge.

## Caveats
- No unseen-species regime exists locally; the website must not offer such queries a reliability.
- Retraining or changing the score invalidates the tables — rerun the export.
- Running the models to produce CLS embeddings stays upstream (`scripts/generate_cls_*` in the main repo).
