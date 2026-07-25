import unittest

from warp_ingest.ingestor_utils.utils import rules, sent_tokenize


class PreProcessingTests(unittest.TestCase):
    def test_sentence_tokenizer(self):
        """
        sentence tokenization tests
        """
        samples = [
            "Effective September 1, 2017, John Smith (“Advisor”) and XYZ, Inc. (“Company”) agree as follows:",
            "Fig. 2 shows a U.S.A. map.",
            "The item at issue is no. 3553.",
            "Computershare Trust Company, N.A. (“Computershare”) is the transfer agent and registrar for our common stock.",
            "valid any day after january 1. not valid on federal holidays, including february 14, or with other in-house events, specials, or happy hour.",
            "LSTM networks, which we preview in Sec. 2, have been successfully",
        ]
        for text in samples:
            sentences = sent_tokenize(text)
            expected = [text]
            self.assertEqual(sentences, expected)

    def test_abbreviation_rules_fire_across_casing(self):
        """The needle prefilter is casefolded, so uppercase/mixed-case
        abbreviations must still be protected from sentence splitting."""
        samples = [
            "FIG. 2 shows a map of the region and its facilities.",
            "See SEC. 4 for the applicable disclosure schedule.",
            "The offices are on Main St. near the harbor.",
        ]
        for text in samples:
            self.assertEqual(sent_tokenize(text), [text])

    def test_prefilter_needle_is_sound(self):
        """A rule's (kind, needle) check must be a *necessary* condition: any
        text its regex matches must also pass the prefilter.  Synthesizes a
        matching text for each rule shape; if the regex matches but the
        prefilter says skip, a live rule would be wrongly pruned."""
        from warp_ingest.ingestor_utils.utils import _space_anchored

        def passes(kind, needle, text):
            cf = text.casefold()
            if kind == "start":
                return cf.startswith(needle)
            if kind == "word":
                return _space_anchored(cf, needle)
            return needle in cf

        for kind, needle, rule, replaced in rules:
            if needle is None:
                continue  # rule always runs; nothing to prove
            abb = replaced.strip().rstrip("_")
            for synth in (f"{abb}. x", f"a {abb}. x", f"\t{abb}. x", f"{abb}."):
                for text in (synth, synth.upper()):
                    if rule.search(text):
                        self.assertTrue(
                            passes(kind, needle, text), (kind, needle, rule.pattern)
                        )

    def test_word_exact_prefilter_is_sound(self):
        """The v3 chunk-candidate check for purely-alphanumeric ``\\s{abb}.\\s``
        rules must also be a *necessary* condition: whenever the rule's regex
        matches a text, the abb must appear in the text's candidate set."""
        from warp_ingest.ingestor_utils.utils import _rule_candidates, _rules_fast

        exact_rules = [r for r in _rules_fast if r[0] == "word_exact"]
        self.assertGreater(len(exact_rules), 50)  # the fast path really applies
        for kind, needle, rule, replaced, loose in exact_rules:
            abb = replaced.strip().rstrip("_")
            synths = [
                f"a {abb}. x",  # wildcard consumes '.'
                f"a {abb}x y",  # wildcard consumes a letter
                f"a {abb}  y",  # wildcard consumes a second whitespace
                f"a {abb.upper()}. x",  # casing via IGNORECASE
                f"\t{abb}Z\ny",  # tab/newline whitespace anchors
            ]
            for text in synths:
                if rule.search(text):
                    exact, _dotted = _rule_candidates(text.casefold())
                    self.assertIn(needle, exact, (needle, rule.pattern, text))

    def test_word_dotted_prefilter_is_sound(self):
        """The anchor-offset check for dotted ``\\s{abb}.\\s`` rules (abb like
        'u.s' whose dots are regex wildcards) must be a necessary condition:
        whenever the rule's regex matches, the abb must be in dotted_ok."""
        from warp_ingest.ingestor_utils.utils import _rule_candidates, _rules_fast

        dotted_rules = [r for r in _rules_fast if r[0] == "word_dotted"]
        self.assertGreater(len(dotted_rules), 10)  # the fast path really applies
        for kind, abb, rule, replaced, loose in dotted_rules:
            synths = [
                f"a {abb}. x",  # canonical dotted form
                f"a {abb}x y",  # trailing wildcard consumes a letter
                f"a {abb.upper()}. x",  # casing via IGNORECASE
                f"\t{abb}Z\ny",  # tab/newline whitespace anchors
                f"a {abb.replace('.', 'Q')}. x",  # interior wildcards non-dot
                f"a {abb.replace('.', ' ')}.  x",  # interior wildcards as spaces
            ]
            for text in synths:
                if rule.search(text):
                    _exact, dotted_ok = _rule_candidates(text.casefold())
                    self.assertIn(abb, dotted_ok, (abb, rule.pattern, text))

    def test_word_candidates_nonascii_casefold(self):
        """Non-ASCII chunks whose casefold shifts lengths (e.g. 'İ' -> 'i̇')
        must still surface the abb as an exact candidate via the prefix
        branch (dotted rules guard on length alignment in sent_tokenize)."""
        from warp_ingest.ingestor_utils.utils import _rule_candidates

        # 'NOİ' casefolds to 'noi̇' (4 chars) — 'no' must still be a candidate
        self.assertIn("no", _rule_candidates("a NOİ x".casefold())[0])
        # Kelvin sign casefolds to 'k'
        self.assertIn("no", _rule_candidates("a noK x".casefold())[0])
