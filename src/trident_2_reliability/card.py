"""The reliability card: a plain-dict payload (what to show) and an HTML formatter (how to show it).

Two separate steps, so the website can render the payload itself or use the ready-made HTML:

    payload = build_card_payload(...)        # plain dict; ReliabilityService.assess() calls this for you
    html    = render_card_html(payload)      # str

This module has no numpy / pandas dependency: the formatter needs nothing but the payload.

Streamlit:   st.markdown(render_card_html(payload), unsafe_allow_html=True)      # or st.html(...) / components.html(..., height=...)
The HTML uses inline styles only (no <style> block, no classes), no blank lines and no indentation, so Markdown renderers keep
it as one HTML block. The "details" disclosure uses <details>, which needs no JavaScript.

Wording: the thing shown is the **prediction reliability**; its values are only Higher, Moderate and Lower (or No estimate).
"""
from __future__ import annotations

import html as _html
import math

from .config import HIGH, LOW, MODERATE, NO_ESTIMATE

CARD_SCHEMA = "reliability_card/1"
BADGE_COLORS = {HIGH: "#1b7f5c", MODERATE: "#b7791f", LOW: "#b3261e", NO_ESTIMATE: "#6b7280"}
_NO_ESTIMATE_TEXT = {
    "no_comparable_neighbours": "Too little comparable data nearby to estimate how reliable this prediction is.",
    "no_table": "No validation statistics are available for this endpoint, so the reliability cannot be estimated.",
}


# ---------------------------------------------------------------------------------------------------------------------
# Payload
# ---------------------------------------------------------------------------------------------------------------------
def definitions(rule: dict) -> dict:
    """One-sentence definition of each reliability level, from the rule the table was built with."""
    g, hi, lo = f"{rule['low_fold_change_error_threshold']:g}", round(100 * rule["high_min_share"]), round(100 * rule["low_max_share"])
    return {
        HIGH: f"In validation, at least {hi}% of predictions with a score like this were within {g}x of the measured value.",
        MODERATE: f"In validation, between {lo}% and {hi}% of predictions with a score like this were within {g}x of the measured value.",
        LOW: f"In validation, fewer than {lo}% of predictions with a score like this were within {g}x of the measured value.",
    }


def statement_text(pct: list[float], decile: int, rule: dict, n_deciles: int = 10) -> str:
    """The sentence shown to every user: the shares (in percent) of the user's own score decile, to one decimal. Not rounded to coarser steps,
    so the three shown numbers can add up to 99.9 or 100.1."""
    g, b = f"{rule['low_fold_change_error_threshold']:g}", f"{rule['high_fold_change_error_threshold']:g}"
    return (f"In validation, of the predictions whose score fell in the same decile as this one (decile {decile} of {n_deciles}), "
            f"about {pct[0]:.1f}% were within {g}× of the measured value, {pct[1]:.1f}% were between {g}× and {b}× off, "
            f"and {pct[2]:.1f}% were more than {b}× off.")


def _experimental(entry: dict, rule: dict, exact_match: dict | None, training_fit: dict | None) -> dict:
    """Add the experimental-data fields to an entry (see ``endpoint_entry``).

    ``experimental_data``: the exact SMILES x effect x species group is in the training data for this endpoint (``training_fit`` is given).
    ``check_source``: reliability is Lower although the final model reproduces the group's experimental data within the first error tier.
    Moderate and Higher never set it. ``exact_match`` then also carries ``train_error_log10`` (final model on its own training data)."""
    entry["experimental_data"] = training_fit is not None
    entry["check_source"] = False
    if training_fit is not None:
        held = exact_match or {}
        entry["exact_match"] = dict(error_log10=held.get("error_log10"), train_error_log10=training_fit["error_log10"],
                                    n_measurements=training_fit.get("n_measurements", held.get("n_measurements")))
        entry["check_source"] = entry["reliability"] == LOW and training_fit["error_log10"] <= math.log10(rule["low_fold_change_error_threshold"])
    return entry


def endpoint_entry(endpoint: str, *, rule: dict, score: float | None = None, lookup: dict | None = None, exact_match: dict | None = None,
                   reported: dict | None = None, reason: str | None = None, training_fit: dict | None = None,
                   knn_cos_sim: float | None = None, max_cos_sim: float | None = None, neighbors_sorted: list[dict] | None = None) -> dict:
    """The card entry of one endpoint.

    lookup: the result of ``ReliabilityTables.lookup`` (``decile``, ``reliability``, ``deciles``) or None. If None the entry is
    'No estimate' with a ``reason`` ('no_comparable_neighbours' when the score is NaN, 'no_table' otherwise).
    reported: optional dict(value_log10, unit, n_measurements): what the training data reported for this exact group.
    exact_match: optional dict(error_log10, n_measurements): the held-out error of this exact group (SMILES x effect x species), if it is in the training data.
    training_fit: optional dict(error_log10, n_measurements) from ``ReliabilityIndex.training_fit``: the final model's own error on this exact group. Its presence
    means experimental data exist for the group: ``experimental_data`` is True and ``check_source`` is set as described in ``_experimental``.
    knn_cos_sim / max_cos_sim: mean / highest cosine similarity of the (at most k) neighbours the score used. neighbors_sorted: those neighbours, most similar first, as dicts
    (smiles, species, species_group, effect, cos_sim, oof_error, training_error) from ``ReliabilityIndex.neighbour_rows``. Both are None / [] for 'No estimate'.
    """
    entry = _experimental(_entry(endpoint, rule, score, lookup, exact_match, reported, reason), rule, exact_match, training_fit)
    entry["knn_cos_sim"] = None if knn_cos_sim is None or math.isnan(knn_cos_sim) else float(knn_cos_sim)
    entry["max_cos_sim"] = None if max_cos_sim is None or math.isnan(max_cos_sim) else float(max_cos_sim)
    entry["neighbors_sorted"] = neighbors_sorted or []
    return entry


def _entry(endpoint, rule, score, lookup, exact_match, reported, reason) -> dict:
    s = None if score is None or math.isnan(score) else score      # NaN score = no eligible neighbour
    if lookup is None or s is None:
        return dict(endpoint=endpoint, reliability=NO_ESTIMATE, score=s, decile=None, n_deciles=None,
                    reason=reason or ("no_comparable_neighbours" if s is None else "no_table"), statement=None, exact_match=exact_match, reported=reported, deciles=[])
    row = lookup["row"]
    pct = [100.0 * float(row[k]) for k in ("within", "mid", "beyond")]
    return dict(
        endpoint=endpoint, reliability=lookup["reliability"], score=s, decile=int(lookup["decile"]), n_deciles=len(lookup["deciles"]), reason=None,
        statement=dict(pct=pct, text=statement_text(pct, lookup["decile"], rule, len(lookup["deciles"]))),
        exact_match=exact_match, reported=reported,
        deciles=[dict(decile=d["decile"], score_lo=d["score_lo"], score_hi=d["score_hi"], n=int(d["n"]),
                      median=d["median"], p25=d["p25"], p75=d["p75"], mean=d["mae"],
                      within=d["within"], mid=d["mid"], beyond=d["beyond"],
                      reliability=d["reliability"], reliability_raw=d["reliability_raw"], is_query=d["decile"] == lookup["decile"])
                 for d in lookup["deciles"]])


def build_card_payload(*, title: str, subtitle: str = "", regime: str, endpoints: list[dict], rule: dict, score_cfg: dict | None = None) -> dict:
    """Assemble the card payload from per-endpoint entries (``endpoint_entry``). The result is JSON-serialisable.

    rule: ``RuleConfig.to_dict()``. Fields: schema, title, subtitle, regime, tiers (low_fold_change_error_threshold, high_fold_change_error_threshold), limits (high_min_share,
    low_max_share), definitions (one sentence per level), endpoints (list of entries).
    """
    return dict(
        schema=CARD_SCHEMA,
        title=title,
        subtitle=subtitle,
        regime=regime,
        tiers=dict(low_fold_change_error_threshold=rule["low_fold_change_error_threshold"], high_fold_change_error_threshold=rule["high_fold_change_error_threshold"]),
        limits=dict(high_min_share=rule["high_min_share"], low_max_share=rule["low_max_share"]),
        score=score_cfg, definitions=definitions(rule), endpoints=endpoints
    )


# ---------------------------------------------------------------------------------------------------------------------
# HTML formatter
# ---------------------------------------------------------------------------------------------------------------------
_TD = "padding:2px 10px;border-bottom:1px solid #eee;text-align:left"


def _e(x) -> str:
    return _html.escape(str(x))


def _missing(v) -> bool:
    return v is None or math.isnan(v)


def _err(v_log10, tag="×") -> str:
    return "&ndash;" if _missing(v_log10) else f"{v_log10:.2f} ({10 ** v_log10:.1f}{tag})"


def _pct(v) -> str:
    return "&ndash;" if _missing(v) else f"{v:.1%}"


def _decile_table(entry: dict, tiers: dict) -> str:
    g, b = f"{tiers['low_fold_change_error_threshold']:g}", f"{tiers['high_fold_change_error_threshold']:g}"
    head = ["Decile", "Median error", "Error IQR (25&ndash;75%)", "Mean error", f"within {g}&times;", f"{g}&ndash;{b}&times;", f"&gt;{b}&times;", "Prediction reliability"]
    rows = ["<tr>" + "".join(f"<th style='{_TD}'>{h}</th>" for h in head) + "</tr>"]
    for d in entry["deciles"]:
        mine = d["is_query"]
        iqr = "&ndash;" if _missing(d["p25"]) or _missing(d["p75"]) else f"{d['p25']:.2f}&ndash;{d['p75']:.2f} ({10 ** d['p25']:.1f}&ndash;{10 ** d['p75']:.1f}&times;)"
        style = "background:#fff3bf;font-weight:600;" if mine else ""
        cells = [f"{d['decile']}{' &larr; this prediction' if mine else ''}", _err(d["median"], "&times;"), iqr, _err(d["mean"], "&times;"),
                 _pct(d["within"]), _pct(d["mid"]), _pct(d["beyond"])]
        rows.append(f"<tr style='{style}'>" + "".join(f"<td style='{_TD}'>{c}</td>" for c in cells)
                    + f"<td style='{_TD};color:{BADGE_COLORS[d['reliability']]}'>{_e(d['reliability'])}</td></tr>")
    return "<table style='border-collapse:collapse;font-size:12px;margin:6px 0'>" + "".join(rows) + "</table>"


def _reported(r: dict | None) -> str:
    if not r:
        return ""
    if r.get("value_log10") is None:
        return f"reported: &ndash; ({int(r['n_measurements'])} measurements)"
    return f"reported: {10 ** float(r['value_log10']):.3g} {_e(r['unit'])} (median of {int(r['n_measurements'])})"


_BADGE_EXPERIMENTAL = "#1d4ed8"


def _experimental_text(r: dict) -> str:
    """The line under the badges of an endpoint that has experimental data."""
    n = r.get("n_measurements")
    out = (f"Experimental data: the model reproduces the experimental median within {10 ** float(r['train_error_log10']):.3g}&times;"
           + ("" if n is None else f" ({'median of ' if int(n) != 1 else ''}{int(n)} measurement{'s' if int(n) != 1 else ''})") + ".")
    if not _missing(r.get("error_log10")):
        out += f" When this combination was held out in validation, the model's error was {10 ** float(r['error_log10']):.3g}&times;."
    return out + " The reliability above is based on held-out errors, so it is conservative for combinations in the training data."


def _check_source(en: dict) -> str:
    return ("<div style='background:#fff3bf;border-left:3px solid #b7791f;padding:4px 8px;margin-top:4px;font-size:12px;color:#000'>"
            "<span aria-hidden='true' style='margin-right:6px'>&#9888;&#65039;</span><b>Warning:</b> When compared to experimental data this prediction is accurate, "
            f"however the reliability assessment still says &lsquo;{_e(en['reliability'])}&rsquo;. Consider looking in detail at the original source for this experimental data.</div>")


def render_card_html(payload: dict) -> str:
    """HTML of the card. ``payload`` is the dict from ``build_card_payload``. Returns one block without newlines."""
    p = payload
    defs = p.get("definitions", {})
    h = ["<div style='font-family:sans-serif;max-width:760px;border:1px solid #ddd;border-radius:8px;padding:12px 16px;margin:10px 0;color:#000;background:#fff'>",
         f"<div style='font-size:15px;font-weight:600;color:#000'>{_e(p['title'])}</div>",
         f"<div style='color:#000;font-size:12px;margin-bottom:8px'>{_e(p.get('subtitle', ''))}</div>"]
    for en in p["endpoints"]:
        lv = en["reliability"]
        h.append("<div style='margin:8px 0;padding-top:6px;border-top:1px solid #eee'>"
                 f"<span style='display:inline-block;width:52px;font-weight:600;color:#000'>{_e(en['endpoint'])}</span>"
                 "<span style='color:#000;font-size:12px;font-weight:600;margin-right:6px'>Prediction reliability</span>"
                 f"<span title='{_e(defs.get(lv, ''))}' style='background:{BADGE_COLORS[lv]};color:#fff;border-radius:10px;padding:2px 10px;font-size:12px'>{_e(lv)}</span>"
                 + (f"<span style='background:{_BADGE_EXPERIMENTAL};color:#fff;border-radius:10px;padding:2px 10px;font-size:12px;margin-left:6px'>Experimental data available</span>"
                    if en.get("experimental_data") else "")
                 + f"<span style='color:#000;font-size:12px;margin-left:12px'>{_reported(en.get('reported'))}</span>"
                 + (f"<div style='color:#000;font-size:12px;margin-top:2px'>{_experimental_text(en['exact_match'])}</div>" if en.get("experimental_data") and en.get("exact_match") else "")
                 + (_check_source(en) if en.get("check_source") else ""))
        if lv == NO_ESTIMATE:
            h.append(f"<div style='color:#000;font-size:12px;margin-top:4px'>{_e(_NO_ESTIMATE_TEXT.get(en.get('reason'), _NO_ESTIMATE_TEXT['no_table']))}</div>")
        else:
            h.append(f"<div style='font-size:13px;margin-top:4px;color:#000'>{_e(en['statement']['text'])}</div>"
                     f"<details><summary style='cursor:pointer;color:#000;font-size:12px'>details for {_e(en['endpoint'])}</summary>{_decile_table(en, p['tiers'])}</details>")
        h.append("</div>")
    h.append("</div>")
    return "".join(h)
