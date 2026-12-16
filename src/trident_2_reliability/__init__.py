"""trident_2_reliability: prediction reliability for TRIDENT-2, from distances to the training data in CLS-embedding space.

Typical website use::

    from trident_2_reliability import ReliabilityService, render_card_html
    svc = ReliabilityService.load("data")
    payload = svc.assess(query_emb, smiles=canonical_smiles, effect="MOR", taxid="8022")     # JSON-serialisable dict
    html = render_card_html(payload)

Regenerating the artifacts (new CLS tables / OOF errors): ``scripts/export_reliability_index.py``. See README.md.
"""
from .card import build_card_payload, endpoint_entry, render_card_html
from .config import ENDPOINTS, HIGH, LEVELS, LOW, MODERATE, NO_ESTIMATE, REGIMES, RuleConfig, ScoreConfig
from .data_io import CLSTable, canonical_smiles, key_endpoint_error, load_cls, load_oof
from .fetch import fetch_data
from .index import ReliabilityIndex
from .neighbours import find_neighbours, neighbour_score
from .reliability import ReliabilityTables, heldout_report
from .service import ReliabilityService
from .validation import build_validation_samples, score_fold

__version__ = "1.0.0"
