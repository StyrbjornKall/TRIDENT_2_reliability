import re
import unittest
from html.parser import HTMLParser

import numpy as np

import _helpers  # noqa: F401
from trident_2_reliability.card import BADGE_COLORS, build_card_payload, definitions, endpoint_entry, render_card_html, round_shares, statement_text
from trident_2_reliability.config import HIGH, LOW, MODERATE, NO_ESTIMATE, RuleConfig, ScoreConfig
from trident_2_reliability.reliability import ReliabilityTables
from test_reliability import samples

VOID = {"br", "hr", "img", "input", "meta", "link"}


class Balanced(HTMLParser):
    def __init__(self):
        super().__init__(); self.stack, self.ok = [], True

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append(tag)

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack.pop() != tag:
            self.ok = False


def visible_text(html):
    import html as H
    return H.unescape(re.sub(r"<[^>]+>", " ", html))


class Card(unittest.TestCase):
    def setUp(self):
        self.rule = RuleConfig(min_fit=100)
        self.t = ReliabilityTables.fit(samples(), self.rule, ScoreConfig(), log=lambda *a: None)
        r = self.rule.to_dict()
        self.entries = [
            endpoint_entry("EC50", rule=r, score=0.2, lookup=self.t.lookup("interpolation", "EC50", 0.2),
                           exact_match=dict(error_log10=0.5, n_measurements=4),
                           reported=dict(value_log10=0.5, unit="mg/l", n_measurements=4)),
            endpoint_entry("EC10", rule=r, score=None, reported=dict(value_log10=None, unit=None, n_measurements=0)),   # no neighbours
            endpoint_entry("NOEC", rule=r, score=0.3, lookup=None),                                                      # no table
        ]
        self.payload = build_card_payload(title="Tom & <b>Jerry</b>", subtitle="MOR · test", regime="interpolation", endpoints=self.entries,
                                          rule=r, score_cfg=ScoreConfig().to_dict())

    def test_payload_contents(self):
        back = self.payload
        self.assertEqual(back["schema"], "reliability_card/1")
        self.assertEqual([e["reliability"] for e in back["endpoints"]][1:], [NO_ESTIMATE, NO_ESTIMATE])
        self.assertEqual(back["endpoints"][1]["reason"], "no_comparable_neighbours"); self.assertEqual(back["endpoints"][2]["reason"], "no_table")

    def test_payload_entry_contents(self):
        e = self.payload["endpoints"][0]
        self.assertIn(e["reliability"], (HIGH, MODERATE, LOW))
        self.assertEqual(sum(e["statement"]["pct"]), 100)
        self.assertEqual(len(e["deciles"]), 10)
        self.assertEqual([d["is_query"] for d in e["deciles"]].count(True), 1)
        self.assertEqual([d for d in e["deciles"] if d["is_query"]][0]["decile"], e["decile"])
        self.assertTrue({"median", "p25", "p75", "mean", "within", "mid", "beyond", "n", "reliability", "reliability_raw"} <= set(e["deciles"][0]))
        self.assertEqual(set(self.payload["definitions"]), {HIGH, MODERATE, LOW})

    def test_html_is_one_block_with_inline_styles_only(self):
        h = render_card_html(self.payload)
        self.assertNotIn("\n", h); self.assertNotIn("<style", h); self.assertNotIn("class=", h); self.assertNotIn("<script", h)
        p = Balanced(); p.feed(h); self.assertTrue(p.ok and not p.stack, "unbalanced tags")

    def test_html_escapes_user_text(self):
        h = render_card_html(self.payload)
        self.assertNotIn("<b>Jerry</b>", h); self.assertIn("&lt;b&gt;Jerry&lt;/b&gt;", h)

    def test_wording(self):
        text = visible_text(render_card_html(self.payload))
        self.assertIn("Prediction reliability", text)
        self.assertEqual(text.count("Prediction reliability"), 3 + 1)                # three endpoint rows + the header of the one decile table
        self.assertNotRegex(text, r"(?i)confiden"); self.assertNotRegex(text, r"\b[Cc]lass(es)?\b")
        self.assertIn("Error IQR (25–75%)", text); self.assertIn("this prediction", text)
        self.assertIn("Too little comparable data nearby", text); self.assertIn("No validation statistics", text)
        self.assertIn("reported: 3.16 mg/l (median of 4)", text)
        self.assertIn("when it was held out, the model's error was 3.16× (median of 4 measurements)", text)

    def test_badge_colours_and_tooltips(self):
        h = render_card_html(self.payload)
        for lv in (HIGH, NO_ESTIMATE):
            self.assertIn(BADGE_COLORS[lv], h)
        self.assertIn("title='In validation, at least 80%", h) if self.payload["endpoints"][0]["reliability"] == HIGH else None

    def test_statement_and_shares(self):
        self.assertEqual(round_shares(0.626, 0.19, 0.184), [60, 20, 20])         # 65+20+20 = 105: the largest share absorbs the remainder
        for w, m, b in [(0.333, 0.333, 0.334), (0.5, 0.25, 0.25), (1.0, 0.0, 0.0), (0.12, 0.88, 0.0)]:
            self.assertEqual(sum(round_shares(w, m, b)), 100)
        s = statement_text([60, 20, 20], 3, self.rule.to_dict())
        self.assertIn("decile 3 of 10", s); self.assertIn("within 5×", s); self.assertIn("more than 50×", s)

    def test_tiers_flow_into_text(self):
        r = RuleConfig(low_fold_change_error_threshold=3, high_fold_change_error_threshold=30, high_min_share=0.7, low_max_share=0.4).to_dict()
        self.assertIn("at least 70%", definitions(r)[HIGH]); self.assertIn("within 3x", definitions(r)[LOW]); self.assertIn("30×", statement_text([1, 2, 3], 1, r))



if __name__ == "__main__":
    unittest.main()
