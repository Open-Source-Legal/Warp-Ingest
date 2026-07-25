import json
import re

import numpy as np
from nltk import PunktSentenceTokenizer, load

nltk_abbs = load("tokenizers/punkt/{}.pickle".format("english"))._params.abbrev_types


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super(NpEncoder, self).default(obj)


nlm_abbs = {
    "u.s",
    "u.s.a",
    "n.w",
    "p.o",
    "po",
    "st",
    "ave",
    "blvd",
    "ctr",
    "cir",
    "ct",
    "dr",
    "mtn",
    "apt",
    "hwy",
    "esq",
    "fig",
    "no",
    "sec",
    "n.a",
    "s.a.b",
    "non-u.s",
    "cap",
    "u.s.c",
    "ste",
}

nlm_special_abbs = {
    "inc",
}

abbs = nltk_abbs | nlm_abbs

nltk_tokenzier = PunktSentenceTokenizer()

rules = []

# Each rule carries a (kind, needle) prefilter: a cheap *necessary* condition
# for the rule's regex to match, so sent_tokenize can skip the regex scan when
# it provably cannot fire.  The abb is interpolated into the pattern raw, so
# its alphanumeric characters are literal (case-insensitive):
#
# - kind "start"  (pattern ``^{abb}.\s``): the text must *begin* with the
#   abb's leading alphanumeric run -> ``text.startswith(needle)``.
# - kind "word"   (pattern ``\s{abb}.\s``): the run must appear immediately
#   after a whitespace character -> _space_anchored().  Anchoring matters:
#   short abbs ("no", "st") occur as bare substrings in most English text,
#   but rarely as a token start, so this prunes ~all non-firing rules.
# - kind "any"    (pattern ``{abb}\.``): plain substring of the longest run.
#
# A needle of None means "always run the rule" (no alphanumeric lead to key on).


def _leading_needle(abb):
    m = re.match(r"[a-z0-9]+", abb.casefold())
    return m.group(0) if m else None


def _any_needle(abb):
    runs = re.findall(r"[a-z0-9]{2,}", abb.casefold())
    return max(runs, key=len) if runs else None


def _space_anchored(text, needle):
    """True iff *needle* occurs at the start of *text* or right after a
    whitespace character — the only placements where a ``\\s{abb}...`` rule
    can fire (start-of-text included to stay conservative)."""
    i = text.find(needle)
    while i != -1:
        if i == 0 or text[i - 1].isspace():
            return True
        i = text.find(needle, i + 1)
    return False


for abb in abbs:
    # match start of the sentence
    pattern = rf"^{abb}.\s"
    replaced = f"{abb}_ "

    # case insensitive replacement for synonyms
    rule = re.compile(pattern, re.IGNORECASE)
    rules.append(("start", _leading_needle(abb), rule, replaced))

    # match token in sentence
    pattern = rf"\s{abb}.\s"
    replaced = f" {abb}_ "

    # case insensitive replacement for synonyms
    rule = re.compile(pattern, re.IGNORECASE)
    rules.append(("word", _leading_needle(abb), rule, replaced))

for abb in nlm_special_abbs:
    pattern = rf"{abb}\."
    replaced = f"{abb}_"
    rule = re.compile(pattern, re.IGNORECASE)
    rules.append(("any", _any_needle(abb), rule, replaced))

# ---------------------------------------------------------------------------
# Prefilter v3 (perf).  A "word" rule's regex is ``\s{abb}.\s``.  ``\s`` and
# ``str.isspace`` are verified equivalent over all of Unicode and whitespace is
# casefold-stable, so whitespace-delimited chunks of the casefolded text see
# exactly the regex's anchor boundaries.  Two fast necessary conditions:
#
# * **word_exact** (abb purely alphanumeric): the match is <ws> + abb + <one
#   char> + <ws>, so the text between the anchors is a chunk equal to either
#   ``abb + c`` (the wildcard consumed a non-space char) or ``abb`` alone (the
#   wildcard consumed a second whitespace).  Membership of abb in the per-text
#   candidate set (every chunk and every chunk minus its final character; all
#   bounded prefixes for the rare non-ASCII chunk, whose casefold may shift
#   lengths) is a *necessary* condition, checked in O(1).
#
# * **word_dotted** (abb like "u.s" / "ph.d" / "s.p.a": alphanumeric runs
#   joined by dots, which the raw f-string interpolation turns into regex
#   wildcards): every *literal* run sits at a fixed offset from the
#   whitespace anchor (wildcards are exactly one char each), and the anchor
#   char itself is alphanumeric, i.e. a chunk start.  One pass over the
#   chunk-start anchors verifies each rule's runs at their offsets plus the
#   trailing whitespace — wildcard positions are deliberately unchecked (they
#   may even be whitespace), keeping the condition necessary-only.  Offsets
#   are only trusted when casefolding preserved the text's length (then the
#   original and casefolded positions align 1:1); the rare shifting text
#   falls back to the older _space_anchored() scan.
#
# Together these cut the surviving regex scans ~30x (measured 27k -> <1k sub
# scans per S-1 exhibit).  Any rule shape not covered keeps its previous
# check, so the surviving-rule sequence — and therefore the output — is
# provably unchanged.
# ---------------------------------------------------------------------------
_MAX_ABB_LEN = max((len(r[3].strip().rstrip("_")) for r in rules), default=8)
_NONSPACE_RUN = re.compile(r"\S+")
_DOTTED_ABB = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]*)+")


def _classify_rules(rule_list):
    """Split ``rules`` into fast-path 5-tuples (kind, key, rule, replaced,
    loose_needle) and build the dotted-rule anchor index."""
    fast = []
    dotted_by_first = {}
    for kind, needle, rule, replaced in rule_list:
        if kind == "word" and needle is not None:
            abb = replaced.strip().rstrip("_")
            if needle == abb and abb.isascii():
                # purely-alphanumeric abb: needle *is* the whole abb
                fast.append(("word_exact", needle, rule, replaced, None))
                continue
            if _DOTTED_ABB.fullmatch(abb):
                runs = abb.split(".")
                checks = []
                off = 0
                for i, run in enumerate(runs):
                    if i > 0 and run:
                        checks.append((off, run))
                    off += len(run) + 1  # the run plus its following wildcard
                # off is now the index (from the anchor) of the regex's
                # trailing ``\s``
                dotted_by_first.setdefault(runs[0][0], []).append(
                    (abb, runs[0], tuple(checks), off)
                )
                fast.append(("word_dotted", abb, rule, replaced, needle))
                continue
        fast.append((kind, needle, rule, replaced, None))
    return fast, dotted_by_first


_rules_fast, _DOTTED_BY_FIRST = _classify_rules(rules)
# Chunk-start anchors that could begin a dotted-rule match: a char from the
# dotted rules' first-letter set not preceded by a non-space (i.e. at a
# whitespace-delimited chunk start).  Scanned in C by the regex engine so the
# Python-level anchor loop below only visits genuinely relevant positions.
_DOTTED_ANCHOR_RE = re.compile(
    r"(?<!\S)[" + re.escape("".join(sorted(_DOTTED_BY_FIRST))) + r"]"
)


def _rule_candidates(text_cf):
    """(exact_cands, dotted_ok) for *text_cf* — see block comment above.

    ``exact_cands`` is the word_exact candidate set (built from the text's
    whitespace-delimited chunks); ``dotted_ok`` the set of dotted abbs whose
    literal runs all line up at some chunk-start anchor."""
    exact = set()
    add = exact.add
    pfx_cap = _MAX_ABB_LEN + 3
    for ch in text_cf.split():
        if ch.isascii():
            add(ch)
            if len(ch) > 1:
                add(ch[:-1])
        else:
            # exotic casefolds can shift lengths; cover bounded prefixes
            for k in range(1, min(len(ch), pfx_cap) + 1):
                add(ch[:k])
    dotted_ok = set()
    n = len(text_cf)
    dotted_by_first = _DOTTED_BY_FIRST
    startswith = text_cf.startswith
    for m in _DOTTED_ANCHOR_RE.finditer(text_cf):
        i = m.start()
        for abb, r1, checks, send in dotted_by_first[text_cf[i]]:
            if abb in dotted_ok:
                continue
            if len(r1) > 1 and not startswith(r1, i):
                continue
            for off, run in checks:
                if not startswith(run, i + off):
                    break
            else:
                j = i + send
                if j < n and text_cf[j].isspace():
                    dotted_ok.add(abb)
    return exact, dotted_ok

# match content inside brackets
# (?<=\() ==> starts with "("
# ([^)]+) ==> repeat not ")"
# (?=\))") ==> ends with ")"
bracket_rule = re.compile(r"(?<=\()([^)]+)(?=\))")
space_rule = re.compile(
    r"\s([.'](?:\s|$|\D))", re.IGNORECASE
)  # Remove any space between punctuations (.')
quotation_pattern = re.compile(r'[”“"‘’\']')


def sent_tokenize(org_texts):
    if not org_texts:
        return org_texts

    sents = []

    # in case org_texts has \n, break it into multiple paragraph
    # edge case for html and markdown
    for org_text in org_texts.split("\n"):
        org_text = space_rule.sub(r"\1", org_text)
        modified_text = re.sub(
            r"^([.,?!]\s+)+", "", org_text
        )  # To handle bug https://github.com/nltk/nltk/issues/2925
        orig_offset = abs(len(org_text) - len(modified_text))

        # do not break bracket
        for span_group in bracket_rule.finditer(modified_text):
            start_byte, end_byte = span_group.span()
            span = modified_text[start_byte:end_byte]
            # skip this logic when span is too big? disabled for now
            # if len(span.split()) >= 10:
            #     continue
            modified_text = modified_text.replace(
                f"({span})",
                f"_{span.replace('.','_')}_",
            )

        # Skip rules whose abbreviation cannot occur in this text: each check
        # is a pure necessary condition for its pattern shape (see the rules
        # block comments), so the surviving rules produce the same result as
        # running all of them — with ~all non-firing regex scans pruned.
        # The candidate sets are built once per text and deliberately NOT
        # invalidated when a rule fires: a firing sub rewrites its match
        # " {abb}<c> " to " {abb}_ " — same length, ASCII, chunk boundaries
        # preserved — so it can only *remove* potential evidence (the new
        # "_" never appears in any abb and "{abb}_"[:-1] is the abb that
        # just fired, which occurs in no other rule).  Stale sets are thus
        # merely over-inclusive, and an extra surviving rule is harmless:
        # its regex simply scans and finds nothing.
        text_cf = modified_text.casefold()
        aligned = len(text_cf) == len(modified_text)
        exact_cands = None  # built lazily on the first word rule
        dotted_ok = None
        for kind, needle, rule, replaced, loose in _rules_fast:
            if needle is not None:
                if kind == "word_exact":
                    if exact_cands is None:
                        exact_cands, dotted_ok = _rule_candidates(text_cf)
                    if needle not in exact_cands:
                        continue
                elif kind == "word_dotted":
                    if aligned:
                        if exact_cands is None:
                            exact_cands, dotted_ok = _rule_candidates(text_cf)
                        if needle not in dotted_ok:
                            continue
                    elif not _space_anchored(text_cf, loose):
                        continue
                elif kind == "start":
                    if not text_cf.startswith(needle):
                        continue
                elif kind == "word":
                    if not _space_anchored(text_cf, needle):
                        continue
                elif needle not in text_cf:
                    continue
            new_text = rule.sub(replaced, modified_text)
            if new_text != modified_text:
                modified_text = new_text
                text_cf = modified_text.casefold()
        # Normalize all the quotation.
        modified_text = quotation_pattern.sub('"', modified_text)

        modified_sents = nltk_tokenzier.tokenize(modified_text)

        offset = orig_offset
        sent_idx = 0
        while offset < len(modified_text) and sent_idx < len(modified_sents):
            if modified_text[offset] == " ":
                offset += 1
                continue

            # cut org_text based on lengths of modified_sent
            modified_sent = modified_sents[sent_idx]
            sents.append(org_text[offset : offset + len(modified_sent)])

            offset += len(modified_sent)
            sent_idx += 1
    if len(sents) >= 2 and re.match(r"^.\.$", sents[0]):
        sents[1] = sents[0] + " " + sents[1]
        sents = sents[1:]

    return sents


def divide_list_into_chunks(lst, n):
    # looping till length l
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def normalize(X):
    norms = np.einsum("ij,ij->i", X, X)
    np.sqrt(norms, norms)

    X /= norms[:, np.newaxis]
    return X


def detect_block_center_aligned(block, page_width):
    center_location = block["box_style"][1] + block["box_style"][3] / 2
    center_aligned = abs(center_location - page_width / 2) < page_width * 0.01
    width_check = block["box_style"][3] * 2 < page_width
    return center_aligned and width_check


def detect_block_center_of_page(block, page_height):
    bottom = block["box_style"][0] + block["box_style"][4]
    center_of_page = (page_height / 3) <= bottom <= ((2 * page_height) / 3)
    return center_of_page


def check_char_is_word_boundary(c):
    if c.isalnum():
        return False
    if c in ["-", "_"]:
        return False
    return True


def blocks_to_sents(blocks, flatten_merged_table=False, debug=False):
    block_texts = []
    block_info = []
    header_block_idx = -1
    header_match_idx = -1
    header_match_idx_offset = -1
    header_block_text = ""
    is_rendering_table = False
    is_rendering_merged_cells = False
    table_idx = 0
    levels = []
    prev_header = None
    block_idx = 0
    for block_idx, block in enumerate(blocks):
        block_type = block["block_type"]
        if block_type == "header":
            if debug:
                print("---", block["level"], block["block_text"])
            header_block_text = block["block_text"]
            header_block_idx = block["block_idx"]
            header_match_idx = header_match_idx_offset + 1
            if (
                prev_header
                and block["level"] <= prev_header["level"]
                and len(levels) > 0
            ):
                while len(levels) > 0 and levels[-1]["level"] >= block["level"]:
                    if debug:
                        print("<<", levels[-1]["level"], levels[-1]["block_text"])
                    levels.pop(-1)
            if debug:
                print(">>", block["block_text"])
            levels.append(block)
            prev_header = block
            if debug:
                print(
                    "-",
                    [
                        str(level["level"]) + "-" + level["block_text"]
                        for level in levels
                    ],
                )
        block["header_text"] = header_block_text
        block["header_block_idx"] = header_block_idx
        block["header_match_idx"] = header_match_idx
        block["block_idx"] = block_idx

        level_chain = []
        for level in levels:
            level_chain.append(
                {"block_idx": level["block_idx"], "block_text": level["block_text"]}
            )
        # remove a level for header
        if block_type == "header":
            level_chain = level_chain[:-1]
        level_chain.reverse()
        block["level_chain"] = level_chain

        # if block_type == "header" or block_type == "table_row":
        if (
            block_type == "header"
            and not is_rendering_table
            and "is_table_start" not in block
        ):
            block_texts.append(block["block_text"])
            # append text from next block to header block
            # TODO: something happened here, it messed up the match_text
            # if block_type == "header" and block_idx + 1 < len(blocks):
            #     block[
            #         "block_text"
            #     ] += blocks[block_idx+1]['block_text']

            block_info.append(block)
            header_match_idx_offset += 1
        elif (
            block_type == "list_item"
            or block_type == "para"
            or block_type == "numbered_list_item"
        ) and not is_rendering_table:
            block_sents = block["block_sents"]
            header_match_idx_offset += len(block_sents)
            for sent in block_sents:
                block_texts.append(sent)
                block_info.append(block)
        elif "is_table_start" in block:
            is_rendering_table = True
            if "has_merged_cells" in block:
                is_rendering_merged_cells = True
        elif (
            "is_table_start" not in block
            and not is_rendering_table
            and block_type == "table_row"
        ):
            block_info.append(block)
            block_texts.append(block["block_text"])
            header_match_idx_offset += 1

        if is_rendering_table:
            if (
                is_rendering_merged_cells
                and "effective_para" in block
                and flatten_merged_table
            ):
                eff_header_block = block["effective_header"]
                eff_para_block = block["effective_para"]

                eff_header_block["header_text"] = block["header_text"]
                eff_header_block["header_block_idx"] = block["block_idx"]
                eff_header_block["header_match_idx"] = header_match_idx_offset + 1
                eff_header_block["level"] = block["level"] + 1
                eff_header_block["level_chain"] = block["level_chain"]

                eff_para_block["header_block_idx"] = block["block_idx"]
                eff_para_block["header_match_idx"] = header_match_idx_offset + 1
                eff_para_block["level"] = block["level"] + 2
                eff_para_block["level_chain"] = [
                    {
                        "block_idx": eff_header_block["block_idx"],
                        "block_text": eff_header_block["block_text"],
                    },
                ] + eff_header_block["level_chain"]
                header_match_idx_offset += 1
                block_info.append(block["effective_header"])
                block_texts.append(block["effective_header"]["block_text"])
                for sent in block["effective_para"]["block_sents"]:
                    block_texts.append(sent)
                    block_info.append(block["effective_para"])
                header_match_idx_offset += len(block["effective_para"]["block_sents"])
            else:
                block["table_idx"] = table_idx
                block_info.append(block)
                block_texts.append(block["block_text"])
                header_match_idx_offset += 1

        if "is_table_end" in block:
            is_rendering_table = False
            table_idx += 1

    return block_texts, block_info


def get_block_texts(blocks):
    block_texts = []
    block_info = []
    for block in blocks:
        block_type = block["block_type"]
        if (
            block_type == "list_item"
            or block_type == "para"
            or block_type == "numbered_list_item"
            or block_type == "header"
        ):
            block_texts.append(block["block_text"])
            block_info.append(block)
    return block_texts, block_info
