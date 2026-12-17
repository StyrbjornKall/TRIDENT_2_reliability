"""Constants and the two small config objects that define the prediction-reliability rule.

Everything that can change the meaning of a lookup table lives in ``ScoreConfig`` / ``RuleConfig``. Both are stored inside
the generated lookup JSON, and the serving code reads them back from there, so a table can never be served with a
different score than the one it was built with.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

ENDPOINTS = ("EC50", "EC10", "NOEC", "LOEC")

#: ``interpolation``: the query chemical is already in the training data. ``unseen_chemical``: it is not (the conservative default).
REGIMES = ("interpolation", "unseen_chemical")

HIGH, MODERATE, LOW, NO_ESTIMATE = "Higher", "Moderate", "Lower", "No estimate"
LEVELS = (HIGH, MODERATE, LOW)  # best -> worst. These are the only values a prediction reliability can take (plus NO_ESTIMATE).

#: neighbour-pool restriction name -> (matching_effect, matching_species_group)
SETTINGS = {"all": (False, False), "effect": (True, False), "group": (False, True), "effect+group": (True, True)}

SCORE_KINDS = ("werr", "err", "sim")


@dataclass(frozen=True)
class ScoreConfig:
    """How the difficulty score of a query is computed from its nearest neighbours (higher score = harder = less reliable).

    kind:    ``werr`` mean OOF error of the k nearest neighbours, weighted by 1/(1-cosine)^2 (default, best in validation);
             ``err`` plain mean OOF error of the k nearest neighbours; ``sim`` negative mean cosine similarity.
    k:       number of neighbours.
    setting: neighbour-pool restriction, one of ``SETTINGS`` (``all`` = no restriction).
    distance_floor: lower bound on the cosine distance (1 - cosine) used in the ``werr`` weight 1/distance^2. It caps the weight of an
             identical or near-identical neighbour (for example the query's own group, when it is in the index) so that it counts a lot
             but does not replace the average over the other neighbours.
    """
    kind: str = "werr"
    k: int = 50
    setting: str = "all"
    distance_floor: float = 0.003

    def __post_init__(self):
        if self.kind not in SCORE_KINDS:
            raise ValueError(f"score kind must be one of {SCORE_KINDS}, got {self.kind!r}")
        if self.setting not in SETTINGS:
            raise ValueError(f"score setting must be one of {tuple(SETTINGS)}, got {self.setting!r}")
        if int(self.k) < 1:
            raise ValueError("k must be >= 1")
        if not 0.0 < float(self.distance_floor) < 1.0:
            raise ValueError("distance_floor must be in (0, 1)")

    @property
    def matching_effect(self) -> bool:
        return SETTINGS[self.setting][0]

    @property
    def matching_species_group(self) -> bool:
        return SETTINGS[self.setting][1]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "ScoreConfig":
        return cls(**(d or {}))


@dataclass(frozen=True)
class RuleConfig:
    """The reliability rule applied to the validation errors in each score decile.

    low_fold_change_error_threshold / high_fold_change_error_threshold: the two error tiers as fold changes (default 5x and 50x). Tunable freely.
    high_min_share: a decile is Higher if at least this share of its predictions are within ``low_fold_change_error_threshold``.
    low_max_share:  a decile is Lower if less than this share is within ``low_fold_change_error_threshold`` (Moderate in between).
    errors:  ``sample`` counts every out-of-fold measurement; ``key`` uses one median error per (chemical, effect, species).
    min_fit: skip regime x endpoint cells with fewer validation rows.
    """
    low_fold_change_error_threshold: float = 5.0
    high_fold_change_error_threshold: float = 50.0
    high_min_share: float = 0.80
    low_max_share: float = 0.50
    errors: str = "sample"
    min_fit: int = 1000

    def __post_init__(self):
        if not 1.0 < self.low_fold_change_error_threshold < self.high_fold_change_error_threshold:
            raise ValueError("need 1 < low_fold_change_error_threshold < high_fold_change_error_threshold")
        if not 0.0 <= self.low_max_share <= self.high_min_share <= 1.0:
            raise ValueError("need 0 <= low_max_share <= high_min_share <= 1")
        if self.errors not in ("sample", "key"):
            raise ValueError("errors must be 'sample' or 'key'")

    @property
    def low_threshold_log10(self) -> float:
        """The first tier in |log10 error| units."""
        return math.log10(self.low_fold_change_error_threshold)

    @property
    def high_threshold_log10(self) -> float:
        """The second tier in |log10 error| units."""
        return math.log10(self.high_fold_change_error_threshold)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict | None) -> "RuleConfig":
        return cls(**(d or {}))
