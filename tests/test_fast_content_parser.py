"""Upgrade guards for the fast front-end's vendored pdfminer logic.

``fast_content_parser`` and ``_CharDictDevice`` replicate small, enumerated
pieces of pdfminer (the content-stream tokenizer's semantics, ``LTChar``'s
bbox math, the ``execute()`` body).  Replicas fossilize: if a pdfminer
upgrade changes the originals, the fast paths keep the *old* behavior while
the fallback paths exhibit the new one — silently, because the runtime
fallback chain hides hard failures too.  These tests make any such drift go
red on the upgrade PR instead:

* **Equivalence tests** use pdfminer's live code as the oracle: the fast
  tokenizer must produce the same token stream as ``PDFContentParser``, and
  the char-dict device must produce the same page objects as the layout-tree
  walk, over real fixtures and a deterministic fuzz corpus.  These catch
  changes in what the copied code *does*.
* **Source-pin tests** hash the upstream sources the copies were derived
  from.  These catch upstream edits even when behavior looks unchanged on
  our fixtures (e.g. a new guard added to ``execute()`` that the copy should
  absorb).  On failure: diff the named upstream source against the copy,
  re-sync if it changed behaviorally, re-run the equivalence tests and the
  corpus hash harness, then update the pinned digest.
"""

import hashlib
import inspect
import io
import os
import random

import pdfplumber
import pytest
from pdfminer.converter import PDFLayoutAnalyzer
from pdfminer.layout import LTChar
from pdfminer.pdfdevice import PDFTextDevice
from pdfminer.pdfinterp import PDFContentParser, PDFPageInterpreter
from pdfminer.pdftypes import list_value, stream_value
from pdfminer.psparser import (
    END_HEX_STRING,
    END_KEYWORD,
    END_LITERAL,
    END_NUMBER,
    END_STRING,
    EOL,
    ESC_STRING,
    HEX,
    HEX_PAIR,
    NONSPC,
    OCT_STRING,
    PSEOF,
    SPC,
    PSBaseParser,
)
from pdfminer.utils import apply_matrix_pt, apply_matrix_rect, translate_matrix

from warp_ingest.file_parser import pdf_plumber_parser as ppp
from warp_ingest.file_parser.fast_content_parser import (
    _BUFSIZ,
    FastContentParser,
    _tokenize,
)

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")
# Small but diverse: plain prose, a contract with form grids, and a ruled
# document (rule lines exercise the inherited paint_path alongside text).
EQUIVALENCE_DOCS = [
    os.path.join(FIXTURES, "s1", "spacex_s1__exhibit41sx1_331523.pdf"),  # 3pp
    os.path.join(FIXTURES, "contracts", "fw_vertigis.pdf"),  # 5pp
    os.path.join(FIXTURES, "USC Title 1 - CHAPTER 1.pdf"),  # 9pp
]


def _drain(parser):
    """Pull every token; normalize the terminal AssertionError (octal
    overflow) the same way for both implementations."""
    tokens = []
    while True:
        try:
            tokens.append(parser.nexttoken())
        except PSEOF:
            break
        except AssertionError as e:
            tokens.append(("ASSERT", str(e)))
            break
    return tokens


def _page_streams(page):
    contents = page.page_obj.contents
    if not contents:
        return []
    return [stream_value(s) for s in list_value(contents)]


# ---------------------------------------------------------------------------
# Equivalence: pdfminer's live implementations are the oracle.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("doc", EQUIVALENCE_DOCS, ids=os.path.basename)
def test_token_stream_matches_pdfminer(doc):
    """FastContentParser must emit the same token stream as pdfminer's
    PDFContentParser on every page (values always; positions too on
    single-stream pages, where both coordinate systems coincide)."""
    with pdfplumber.open(doc) as pdf:
        for page in pdf.pages:
            streams = _page_streams(page)
            if not streams:
                continue
            orig = _drain(PDFContentParser(list(streams)))
            fast = _drain(FastContentParser(list(streams)))
            ov = [
                t if isinstance(t, tuple) and t[0] == "ASSERT" else t[1] for t in orig
            ]
            fv = [
                t if isinstance(t, tuple) and t[0] == "ASSERT" else t[1] for t in fast
            ]
            assert ov == fv, f"token values diverged on page {page.page_number}"
            if len(streams) == 1:
                op = [t[0] for t in orig if not (t and t[0] == "ASSERT")]
                fp = [t[0] for t in fast if not (t and t[0] == "ASSERT")]
                assert op == fp, f"token positions diverged on page {page.page_number}"
            page.flush_cache()


@pytest.mark.parametrize("doc", EQUIVALENCE_DOCS, ids=os.path.basename)
def test_device_objects_match_layout_tree(doc):
    """The char-dict device (inlined LTChar math, fast tokenizer) must produce
    byte-identical char/line/rect dicts to the layout-tree walk, which runs
    pdfminer's real LTChar / aggregator / stock tokenizer."""
    with pdfplumber.open(doc) as pdf:
        for page in pdf.pages:
            device_chars, device_lines, device_rects = ppp._device_page_objects(page)
            tree_chars, tree_lines, tree_rects = ppp._fast_page_objects(page)
            assert device_chars == tree_chars, f"chars diverged p{page.page_number}"
            assert device_lines == tree_lines, f"lines diverged p{page.page_number}"
            assert device_rects == tree_rects, f"rects diverged p{page.page_number}"
            page.flush_cache()


def test_tokenizer_fuzz_matches_pdfminer():
    """Deterministic fuzz over the tokenizer's edge branches (strings with
    escapes/octals, hexstrings, literals with hex escapes, comments, numbers,
    dict markers, raw bytes) — the live PSBaseParser is the oracle."""

    def orig_tokens(data):
        return [
            t if isinstance(t, tuple) and t[0] == "ASSERT" else t[1]
            for t in _drain(PSBaseParser(io.BytesIO(data)))
        ]

    def fast_tokens(data):
        n = len(data)

        def chunk_end(pos):
            return pos == n - 1 or pos % _BUFSIZ == _BUFSIZ - 1

        tokens, poison = _tokenize(data + b"\n", 0, chunk_end)
        out = [t for _, t in tokens]
        if poison is not None:
            out.append(("ASSERT", str(poison)))
        return out

    rng = random.Random(20260725)
    pieces = [bytes([b]) for b in range(256)] + [
        b"(",
        b")",
        b"\\",
        b"\\\\",
        b"\\(",
        b"\\)",
        b"\\n",
        b"\\r\n",
        b"\\\r\n",
        b"\\\r",
        b"\\777",
        b"\\40",
        b"\\4",
        b"(nested(deep))",
        b"<",
        b">",
        b"<<",
        b">>",
        b"<41 42>",
        b"<4>",
        b"< 41\t42 >",
        b"<>",
        b"/Name",
        b"/N#41me",
        b"/#",
        b"/A#",
        b"/A#4",
        b"%c\n",
        b"%",
        b"12",
        b"-3",
        b"+",
        b"-",
        b".",
        b"1.",
        b".5",
        b"1.2.3",
        b"12-34",
        b"1e5",
        b"true",
        b"false",
        b"truex",
        b"Tj",
        b"T*",
        b"'",
        b'"',
        b"[",
        b"]",
        b"{",
        b"}",
        b" ",
        b"\n",
        b"\r",
        b"\r\n",
        b"\t",
        b"\x00",
    ]
    for _ in range(500):
        data = b"".join(rng.choice(pieces) for _ in range(rng.randint(1, 50)))
        assert orig_tokens(data) == fast_tokens(data), f"fuzz diverged on {data!r}"
    # The \<CR><LF>-at-chunk-edge artifact, straddling the 4096 boundary.
    for pad in range(4090, 4100):
        data = b"(" + b"a" * pad + b"\\\r\n" + b"tail) 12 (x\\\r) Tj /A#"
        assert orig_tokens(data) == fast_tokens(data), f"chunk-edge pad={pad}"


# ---------------------------------------------------------------------------
# Source pins: the upstream code the copies were derived from.
# ---------------------------------------------------------------------------

# Digests of inspect.getsource() for every upstream surface that
# fast_content_parser / _CharDictDevice replicate rather than inherit.
# Pinned against pdfminer.six 20260107.  A failure here means pdfminer
# changed a surface we vendored — see the module docstring for the re-sync
# procedure before updating a digest.
_PINNED_SOURCES = {
    "PDFPageInterpreter.execute": (
        "20909827cdb83ad1c49936ad6bb640181ac2bff993267df92d946e5dfb3ae2bc"
    ),
    "LTChar.__init__": (
        "95698f8d55dba6ca08c5d7427b8e8c3fa46f50bd08b6189e8cd01b6a21f32e5e"
    ),
    "PDFTextDevice.render_string": (
        "a86126216a21eaa90a49b00199d23049b22d49ce03badd5c0b91ad52c6077b3a"
    ),
    "PDFTextDevice.render_string_horizontal": (
        "c52ab08b8417e394166478ba1b3bf4d90da3516a14da548d2a3ac35f72d832c6"
    ),
    "PDFLayoutAnalyzer.render_char": (
        "46aa7d7858ff406a298ea16259f855a9c120e98abb55b4ce1cd9de302cf4d8c8"
    ),
    "PDFLayoutAnalyzer.handle_undefined_char": (
        "136073c97abb4337f025ad8a0f53448dbfceb8cae0279e6a7c7646e524258168"
    ),
    "PSBaseParser._parse_main": (
        "dfd6276ae19f48ab5ee220d8be4962a267f820cd45d1b6af2256af20aa6dd4b5"
    ),
    "PSBaseParser._parse_comment": (
        "460eaebc9869df26012a1088078144c7c3ebfc0d98bcb6f223edb6fe5518dd48"
    ),
    "PSBaseParser._parse_literal": (
        "715bfe5ba8d8b59a2d9feb3f5175233ed1e1704876d32c02095697ad15323940"
    ),
    "PSBaseParser._parse_literal_hex": (
        "e6a2442339983f1bd865ca6b7e1c6cac0b788d46cb7e55980af21e5dc5a75880"
    ),
    "PSBaseParser._parse_number": (
        "bb8f12fcc28efbd913ecc99aa98c667cb39f979d659d3c94715bc9c53108a1cf"
    ),
    "PSBaseParser._parse_float": (
        "1140cc48fe24f185a76150672c81685903c7c2169185d8b453c40714a63ed265"
    ),
    "PSBaseParser._parse_keyword": (
        "b108a00b027eb1ed5eae307a7463d8a1c69b8e155a2e1b8f6c155540c0d1bcce"
    ),
    "PSBaseParser._parse_string": (
        "3c7b11cad24281264304a0db91d8f2cb08c69aae3aa67b4392ff842170141a6a"
    ),
    "PSBaseParser._parse_string_1": (
        "b7aefbf7c40ca40ba274583f8bf18d1815b8016236cc74f03939f5a5840a5068"
    ),
    "PSBaseParser._parse_wopen": (
        "4e54c29eac7398097616bcfef61b26445c106e83ff8fcd6efe3aa8887a1a29c9"
    ),
    "PSBaseParser._parse_wclose": (
        "b64831036764588fea06d371346aced384b83ff1773a2805da7acb6a393e6489"
    ),
    "PSBaseParser._parse_hexstring": (
        "8e0e93b94ac4a09c374cd9dbbad344d536e20848245424264927a1495063a50c"
    ),
    "PSBaseParser.nexttoken": (
        "f4f77189817d9a9b97d879aee82d449c51017af051a456dddba3ed7f5b80c291"
    ),
    "utils.apply_matrix_pt": (
        "fdb14ef75fa17285a6cc7503179aac9cd6a191ecf204900545cd9895e1169421"
    ),
    "utils.apply_matrix_rect": (
        "d38e2c5d6670a2496d8a91619a9b13145c06ecc911a379161a66b7f1fe0a8285"
    ),
    "utils.translate_matrix": (
        "6552cdb71674da7062c9f77d3762fb09e0f0d741a837800c4b363c1dfb3f2df6"
    ),
}

_PINNED_OBJECTS = {
    "PDFPageInterpreter.execute": PDFPageInterpreter.execute,
    "LTChar.__init__": LTChar.__init__,
    "PDFTextDevice.render_string": PDFTextDevice.render_string,
    "PDFTextDevice.render_string_horizontal": (PDFTextDevice.render_string_horizontal),
    "PDFLayoutAnalyzer.render_char": PDFLayoutAnalyzer.render_char,
    "PDFLayoutAnalyzer.handle_undefined_char": (
        PDFLayoutAnalyzer.handle_undefined_char
    ),
    "PSBaseParser._parse_main": PSBaseParser._parse_main,
    "PSBaseParser._parse_comment": PSBaseParser._parse_comment,
    "PSBaseParser._parse_literal": PSBaseParser._parse_literal,
    "PSBaseParser._parse_literal_hex": PSBaseParser._parse_literal_hex,
    "PSBaseParser._parse_number": PSBaseParser._parse_number,
    "PSBaseParser._parse_float": PSBaseParser._parse_float,
    "PSBaseParser._parse_keyword": PSBaseParser._parse_keyword,
    "PSBaseParser._parse_string": PSBaseParser._parse_string,
    "PSBaseParser._parse_string_1": PSBaseParser._parse_string_1,
    "PSBaseParser._parse_wopen": PSBaseParser._parse_wopen,
    "PSBaseParser._parse_wclose": PSBaseParser._parse_wclose,
    "PSBaseParser._parse_hexstring": PSBaseParser._parse_hexstring,
    "PSBaseParser.nexttoken": PSBaseParser.nexttoken,
    "utils.apply_matrix_pt": apply_matrix_pt,
    "utils.apply_matrix_rect": apply_matrix_rect,
    "utils.translate_matrix": translate_matrix,
}


@pytest.mark.parametrize("name", sorted(_PINNED_SOURCES), ids=str)
def test_vendored_upstream_source_unchanged(name):
    import pdfminer

    actual = hashlib.sha256(
        inspect.getsource(_PINNED_OBJECTS[name]).encode()
    ).hexdigest()
    assert actual == _PINNED_SOURCES[name], (
        f"pdfminer ({pdfminer.__version__}) changed {name}, which "
        "fast_content_parser/_CharDictDevice replicate. Diff it against the "
        "vendored copy, re-sync if the change is behavioral, re-run this "
        "module's equivalence tests plus the corpus hash harness, then "
        "update the pinned digest."
    )


def test_tokenizer_constants_match_pdfminer():
    """The character classes and escape table mirrored into _tokenize must
    stay in lockstep with pdfminer's regex definitions."""
    assert PSBaseParser.BUFSIZ == _BUFSIZ
    assert EOL.pattern == rb"[\r\n]"
    assert SPC.pattern == rb"\s"
    assert NONSPC.pattern == rb"\S"
    assert HEX.pattern == rb"[0-9a-fA-F]"
    assert END_LITERAL.pattern == rb"[#/%\[\]()<>{}\s]"
    assert END_KEYWORD.pattern == rb"[#/%\[\]()<>{}\s]"
    assert END_HEX_STRING.pattern == rb"[^\s0-9a-fA-F]"
    assert HEX_PAIR.pattern == rb"[0-9a-fA-F]{2}|."
    assert END_NUMBER.pattern == rb"[^0-9]"
    assert END_STRING.pattern == rb"[()\134]"
    assert OCT_STRING.pattern == rb"[0-7]"
    assert ESC_STRING == {
        b"b": 8,
        b"t": 9,
        b"n": 10,
        b"f": 12,
        b"r": 13,
        b"(": 40,
        b")": 41,
        b"\\": 92,
    }
