"""Fast PDF content-stream tokenizer (drop-in for pdfminer's PSBaseParser).

pdfminer tokenizes content streams through a per-chunk state machine
(``PSBaseParser._parse_main`` and friends): every token costs several Python
method dispatches, 4096-byte buffer refills, and byte-slice comparisons — in
profile it is ~half the whole front-end.  This module produces the *same*
token stream in one pass over the concatenated stream bytes, then feeds it to
the unmodified ``PSStackParser``/``PDFContentParser`` stack machine, so
``nextobject()``/``do_keyword``/inline-image handling behave exactly as
before.

Faithfulness notes (each mirrors a quirk of the original, deliberately):

* Streams are joined with a single ``b"\\n"``: pdfminer flushes a token in
  progress when the input switches streams by "tacking on whitespace"
  (pdfminer #1157), and inside a string/hexstring the tacked ``\\n`` becomes
  token *content* — exactly what the joiner byte reproduces.  A trailing
  sentinel ``b"\\n"`` likewise reproduces the end-of-input flush.
* ``\\<CR><LF>`` inside a literal string consumes both bytes **unless** the
  ``\\r`` is the last byte of one of pdfminer's 4096-byte read chunks (the
  original's lookahead cannot cross a chunk edge, so it consumes only the
  ``\\r`` and the following ``\\n`` re-enters the string scan as ordinary
  content).  ``chunk_end`` replicates the original chunk geometry (per
  stream, 4096 bytes) so even this artifact matches byte-for-byte.
* A string octal escape ``\\4xx``-``\\7xx`` (value >= 256) raises
  ``AssertionError`` in the original — but only *when parsing reaches it*.
  This tokenizer scans eagerly (including bytes the original never
  tokenizes, e.g. inline-image data), so the overflow must not raise here:
  the token list is truncated at the offending position and ``nexttoken``
  re-raises the recorded error when consumption actually reaches it.
  Positions the original never consumes therefore never raise.
* Number/keyword/literal parse errors drop the token silently (``int``/
  ``float`` failures), unknown string escapes drop the escaped character,
  ``%`` comments are skipped, a lone ``>`` vanishes, ``\\x00`` is skipped,
  and an unterminated string/hexstring at end of input yields no token —
  all as in the original.

Token *positions* are offsets into the concatenated buffer.  They are only
ever consumed by this parser itself (``seek``/``get_inline_data`` for inline
images), so internal consistency is all that is required; after an inline
image's binary data is skipped the remainder is re-tokenized from the resume
offset, exactly as the original re-parses from its post-image position.
"""

from bisect import bisect_right
from io import BytesIO

from pdfminer import settings as pdfminer_settings
from pdfminer.pdfinterp import (
    PDFContentParser,
    PDFInterpreterError,
    PDFPageInterpreter,
)
from pdfminer.pdftypes import stream_value
from pdfminer.psparser import (
    ESC_STRING,
    HEX_PAIR,
    KEYWORD_DICT_BEGIN,
    KEYWORD_DICT_END,
    KWD,
    LIT,
    PSEOF,
    SPC,
    PSKeyword,
    PSStackParser,
    keyword_name,
)

# re's bytes \s class: [ \t\n\x0b\x0c\r] (what NONSPC skips over).
_RE_SPACE = frozenset(b"\t\n\x0b\x0c\r ")
_END_LITERAL = frozenset(b"#/%[]()<>{}\t\n\x0b\x0c\r ")
_END_KEYWORD = _END_LITERAL
_DIGITS = frozenset(b"0123456789")
_OCT_DIGITS = frozenset(b"01234567")
_HEX_DIGITS = frozenset(b"0123456789abcdefABCDEF")
_HEX_OR_SPACE = _HEX_DIGITS | _RE_SPACE
_ALPHA = frozenset(b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
_ESC_MAP = {k[0]: v for k, v in ESC_STRING.items()}
_BUFSIZ = 4096  # PSBaseParser.BUFSIZ
# re's bytes \s chars, as a translate() deletion table argument.
_SPACE_BYTES = b"\t\n\x0b\x0c\r "


def _decode_hexstring(curtoken):
    """Decode a hexstring body exactly like the original's
    ``HEX_PAIR.sub(lambda m: bytes((int(m.group(0), 16),)), SPC.sub(b"", t))``:
    whitespace stripped, hex pairs decoded, an odd trailing digit decoded as
    its own (low) value."""
    cleaned = curtoken.translate(None, _SPACE_BYTES)
    if len(cleaned) % 2:
        return bytes.fromhex(cleaned[:-1].decode("ascii")) + bytes(
            (int(cleaned[-1:], 16),)
        )
    return bytes.fromhex(cleaned.decode("ascii"))


class _OctalOverflow(Exception):
    """Internal marker: eager scan hit an octal escape >= 256 (see module
    docstring); carries the AssertionError the original would raise."""

    def __init__(self, error):
        self.error = error


def _tokenize(data, start, chunk_end):
    """Return pdfminer-identical ``(pos, token)`` pairs from ``data[start:]``.

    ``chunk_end(pos)`` must return True when ``pos`` is the final byte of one
    of the original parser's read chunks (see module docstring).  Returns
    ``(tokens, poison)`` where ``poison`` is the AssertionError to raise when
    consumption reaches the end of ``tokens`` (None normally).
    """
    tokens = []
    append = tokens.append
    n = len(data)
    i = start
    kwd = KWD
    lit = LIT
    try:
        while i < n:
            # ---- _parse_main: skip whitespace (re bytes \s) ----
            c = data[i]
            if c in _RE_SPACE:
                i += 1
                continue
            j = i
            if c == 0x25:  # '%' comment -- ignored through EOL
                i = j + 1
                while i < n and data[i] not in (13, 10):
                    i += 1
            elif c == 0x2F:  # '/' literal name (with #xx hex escapes)
                parts = []
                k = j + 1
                dropped = False
                while True:
                    s = k
                    while k < n and data[k] not in _END_LITERAL:
                        k += 1
                    parts.append(data[s:k])
                    if k < n and data[k] == 0x23:  # '#'
                        hex_digits = b""
                        k += 1
                        while (
                            k < n and len(hex_digits) < 2 and data[k] in _HEX_DIGITS
                        ):
                            hex_digits += data[k : k + 1]
                            k += 1
                        if k >= n - 1:
                            # Hex-escape state at end of input: the original's
                            # one-shot EOF flush exits the hex state but never
                            # re-runs the literal state, so the pending token
                            # is dropped and parsing ends.
                            dropped = True
                            break
                        if hex_digits:
                            parts.append(bytes((int(hex_digits, 16),)))
                        continue
                    break
                if dropped:
                    break
                curtoken = b"".join(parts)
                try:
                    name = str(curtoken, "utf-8")
                except Exception:
                    name = curtoken
                append((j, lit(name)))
                i = k
            elif c in (0x2D, 0x2B) or c in _DIGITS:  # sign / digit -> number
                k = j + 1
                while k < n and data[k] in _DIGITS:
                    k += 1
                if k < n and data[k] == 0x2E:  # '.' -> float
                    k += 1
                    while k < n and data[k] in _DIGITS:
                        k += 1
                    try:
                        append((j, float(data[j:k])))
                    except ValueError:
                        pass
                else:
                    try:
                        append((j, int(data[j:k])))
                    except ValueError:
                        pass
                i = k
            elif c == 0x2E:  # '.' -> float
                k = j + 1
                while k < n and data[k] in _DIGITS:
                    k += 1
                try:
                    append((j, float(data[j:k])))
                except ValueError:
                    pass
                i = k
            elif c in _ALPHA:  # keyword
                k = j + 1
                while k < n and data[k] not in _END_KEYWORD:
                    k += 1
                curtoken = data[j:k]
                if curtoken == b"true":
                    append((j, True))
                elif curtoken == b"false":
                    append((j, False))
                else:
                    append((j, kwd(curtoken)))
                i = k
            elif c == 0x28:  # '(' literal string
                paren = 1
                parts = []
                k = j + 1
                closed = False
                while k < n:
                    s = k
                    b = data[k]
                    while b not in (0x28, 0x29, 0x5C):
                        k += 1
                        if k >= n:
                            break
                        b = data[k]
                    parts.append(data[s:k])
                    if k >= n:
                        break
                    if b == 0x5C:  # backslash escape
                        k += 1
                        if k >= n:
                            break
                        octal = b""
                        while k < n and len(octal) < 3 and data[k] in _OCT_DIGITS:
                            octal += data[k : k + 1]
                            k += 1
                        if octal:
                            chrcode = int(octal, 8)
                            if chrcode >= 256:
                                raise _OctalOverflow(
                                    AssertionError(
                                        f"Invalid octal {octal!r} ({chrcode})"
                                    )
                                )
                            parts.append(bytes((chrcode,)))
                            continue
                        e = data[k]
                        mapped = _ESC_MAP.get(e)
                        if mapped is not None:
                            parts.append(bytes((mapped,)))
                            k += 1
                        elif (
                            e == 0x0D
                            and k + 1 < n
                            and data[k + 1] == 0x0A
                            and not chunk_end(k)
                        ):
                            # \<CR><LF>: both skipped -- unless the CR sits on
                            # a chunk edge, where the original's lookahead
                            # fails and only the CR is consumed (the LF then
                            # re-enters the string scan as ordinary content).
                            k += 2
                        else:
                            k += 1  # unknown escape: character dropped
                    elif b == 0x28:  # nested '('
                        paren += 1
                        parts.append(b"(")
                        k += 1
                    else:  # ')'
                        paren -= 1
                        if paren:
                            parts.append(b")")
                            k += 1
                        else:
                            append((j, b"".join(parts)))
                            k += 1
                            closed = True
                            break
                if not closed:
                    break  # unterminated at end of input: token dropped
                i = k
            elif c == 0x3C:  # '<'
                if j + 1 < n and data[j + 1] == 0x3C:
                    append((j, KEYWORD_DICT_BEGIN))
                    i = j + 2
                else:
                    # hexstring: runs over hex digits + whitespace; ends at
                    # the first other char (which is NOT consumed -- a '>'
                    # terminator then vanishes via the lone-'>' rule below).
                    k = j + 1
                    while k < n and data[k] in _HEX_OR_SPACE:
                        k += 1
                    if k >= n:
                        break  # unterminated at end of input: dropped
                    append((j, _decode_hexstring(data[j + 1 : k])))
                    i = k
            elif c == 0x3E:  # '>'
                if j + 1 < n and data[j + 1] == 0x3E:
                    append((j, KEYWORD_DICT_END))
                    i = j + 2
                else:
                    i = j + 1  # lone '>': silently dropped
            elif c == 0x00:
                i = j + 1
            else:
                append((j, kwd(data[j : j + 1])))
                i = j + 1
    except _OctalOverflow as exc:
        return tokens, exc.error
    return tokens, None


class FastContentParser(PDFContentParser):
    """``PDFContentParser`` whose ``nexttoken`` serves pre-tokenized tokens.

    The stack machine (``nextobject``/``do_keyword``, including the inline
    image BI/ID/EI protocol) is inherited unchanged; ``get_inline_data``
    still scans the raw bytes through the (single, concatenated) file
    object, and the remainder is re-tokenized from the resume offset."""

    def __init__(self, streams):
        if not streams:
            raise PSEOF("no streams")
        datas = [stream_value(s).get_data() for s in streams]
        self.data = b"\n".join(datas) + b"\n"
        # Original chunk geometry, for the \<CR><LF> chunk-edge artifact: a
        # position is a chunk end if it is the last byte of a stream or at a
        # 4096-byte read boundary within its stream.
        bases = []
        ends = set()
        off = 0
        for d in datas:
            bases.append(off)
            if d:
                ends.add(off + len(d) - 1)
            off += len(d) + 1  # + joiner byte

        def chunk_end(pos, _bases=bases, _ends=ends):
            if pos in _ends:
                return True
            k = bisect_right(_bases, pos) - 1
            return (pos - _bases[k]) % _BUFSIZ == _BUFSIZ - 1

        self._chunk_end = chunk_end
        self._fast_tokens = []
        self._tok_i = 0
        self._poison = None
        self._in_inline_scan = False
        # PDFContentParser attribute compatibility: the single concatenated
        # buffer is the whole input, already materialized.
        self.streams = []
        self.istream = 0
        self.fp = BytesIO(self.data)
        PSStackParser.__init__(self, self.fp)

    def _retokenize_from(self, pos):
        self._fast_tokens, self._poison = _tokenize(self.data, pos, self._chunk_end)
        self._tok_i = 0

    def seek(self, pos):
        PDFContentParser.seek(self, pos)
        if not self._in_inline_scan:
            self._retokenize_from(pos)

    def nexttoken(self):
        i = self._tok_i
        toks = self._fast_tokens
        if i >= len(toks):
            if self._poison is not None:
                # consumption reached an octal escape the original would
                # raise on (see module docstring)
                raise self._poison
            raise PSEOF("Unexpected EOF")
        self._tok_i = i + 1
        return toks[i]

    def get_inline_data(self, pos, target=b"EI"):
        # The raw byte scan drives fp/buf/charpos; skip the wasted retokenize
        # of the pre-image seek and re-tokenize once from the resume offset.
        self._in_inline_scan = True
        try:
            result = PDFContentParser.get_inline_data(self, pos, target=target)
        finally:
            self._in_inline_scan = False
        self._retokenize_from(self.bufpos + self.charpos)
        return result


class FastPageInterpreter(PDFPageInterpreter):
    """``PDFPageInterpreter`` that parses content via FastContentParser.

    ``execute`` is the original method body with only the parser class
    swapped and debug logging elided (``dup()`` uses ``self.__class__``, so
    Form XObjects recurse through this class too)."""

    def execute(self, streams):
        valid_streams = []
        self.stream_ids.clear()
        for obj in streams:
            stream = stream_value(obj)
            if stream.objid is None:
                # Inline streams without object IDs can't be tracked for
                # circular refs (mirrors the original's skip).
                continue
            if stream.objid in self.parent_stream_ids:
                continue
            valid_streams.append(stream)
            self.stream_ids.add(stream.objid)
        try:
            parser = FastContentParser(valid_streams)
        except PSEOF:
            # empty page
            return
        # Operator dispatch cache: keywords are interned singletons, so the
        # method lookup (name mangling + hasattr + getattr + co_argcount)
        # need only run once per distinct operator instead of per occurrence.
        op_cache = {}
        op_cache_get = op_cache.get
        pop = self.pop
        push = self.push
        while True:
            try:
                (_, obj) = parser.nextobject()
            except PSEOF:
                break
            if isinstance(obj, PSKeyword):
                entry = op_cache_get(obj)
                if entry is None:
                    name = keyword_name(obj)
                    method = "do_{}".format(
                        name.replace("*", "_a")
                        .replace('"', "_w")
                        .replace(
                            "'",
                            "_q",
                        )
                    )
                    if hasattr(self, method):
                        func = getattr(self, method)
                        entry = (func, func.__code__.co_argcount - 1)
                    else:
                        entry = (None, name)
                    op_cache[obj] = entry
                func, nargs = entry
                if func is None:
                    if pdfminer_settings.STRICT:
                        error_msg = f"Unknown operator: {nargs!r}"
                        raise PDFInterpreterError(error_msg)
                elif nargs:
                    args = pop(nargs)
                    if len(args) == nargs:
                        func(*args)
                else:
                    func()
            else:
                push(obj)
