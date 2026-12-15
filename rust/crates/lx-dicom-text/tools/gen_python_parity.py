"""Generate exact Python-``re`` parity tables for the ``lx-dicom-text`` crate.

Python's ``re`` and Rust's ``regex`` crate disagree on several Unicode details:

* Python ``\\s`` (``str.isspace``) contains U+001C..U+001F, Rust ``\\s`` does not.
* Python ``\\w`` is ``str.isalnum() or "_"``; Rust ``\\w`` also contains combining
  marks, all connector punctuation and ZWJ/ZWNJ, but not ``No`` digits such as ``²``.
* ``re.IGNORECASE`` uses Python's simple lowercase mapping plus a small
  equivalence table (``ß``/``ẞ``, ``s``/``ſ``, ``i``/``ı``/``İ``, Kelvin sign ...),
  while Rust uses Unicode simple case folding.

Instead of approximating, this script parses every Python pattern with Python's own
parser and replaces every character-consuming atom by an explicit Rust character
class obtained by asking Python's engine which code points it matches. ``\\b`` is
kept as a Rust word boundary; the crate maps the few characters whose word-ness
differs onto sentinels before matching (see ``src/pyre.rs``), which this script
verifies is safe for every atom of a ``\\b`` pattern.

Lookbehind, lookahead and backreferences are rejected; those patterns are ported as
explicit scanners in Rust.

Run from the repository root::

    .venv/bin/python rust/crates/lx-dicom-text/tools/gen_python_parity.py

``tests/test_dicom_text_parity_tables.py`` fails when the committed output drifts.
"""

from __future__ import annotations

import _sre  # pyright: ignore[reportMissingModuleSource]
import re
import re._constants as _c  # pyright: ignore[reportMissingModuleSource]
import sys
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from re import (
    _casefix,  # pyright: ignore[reportMissingModuleSource]
    _parser,  # pyright: ignore[reportMissingModuleSource]
)

OUTPUT = Path(__file__).resolve().parents[1] / "src" / "generated.rs"

MAX_CP = 0x110000
_CHARS = [cp for cp in range(MAX_CP) if not 0xD800 <= cp <= 0xDFFF]
_ALL = "".join(chr(cp) for cp in _CHARS)

# Sentinels used by ``src/pyre.rs`` when a ``\b`` pattern sees a character whose
# Python and Rust word-ness differ. They must match exactly like the characters
# they replace for every atom used together with ``\b``.
SENTINEL_WORD = 0x4E00  # CJK ideograph: Python and Rust word, not a decimal digit.
SENTINEL_NON_WORD = 0xE000  # Private use: neither Python nor Rust word.
_DIVERGENT_CATEGORIES = {"Mn", "Mc", "Me", "No", "Pc", "Cf"}


def _ranges(cps: Iterable[int]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for cp in sorted(cps):
        if out and out[-1][1] + 1 == cp:
            out[-1] = (out[-1][0], cp)
        else:
            out.append((cp, cp))
    return out


def _single_char_set(compiled: re.Pattern[str]) -> frozenset[int]:
    return frozenset(ord(m.group(0)) for m in compiled.finditer(_ALL))


_ATOM_CACHE: dict[tuple[str, int], frozenset[int]] = {}


def _atom_set(node: tuple[object, object], flags: int, state: object) -> frozenset[int]:
    key = (repr(node), flags & re.IGNORECASE)
    cached = _ATOM_CACHE.get(key)
    if cached is not None:
        return cached
    sub = _parser.SubPattern(state, [node])  # type: ignore[arg-type]
    compiled = re._compiler.compile(sub, flags)  # type: ignore[attr-defined]
    result = _single_char_set(compiled)
    _ATOM_CACHE[key] = result
    return result


def _class_source(cps: frozenset[int]) -> str:
    parts: list[str] = []
    for lo, hi in _ranges(cps):
        if lo == hi:
            parts.append(f"\\x{{{lo:X}}}")
        else:
            parts.append(f"\\x{{{lo:X}}}-\\x{{{hi:X}}}")
    if not parts:
        raise ValueError("empty character class")
    return "[" + "".join(parts) + "]"


def _literal_source(cp: int) -> str:
    ch = chr(cp)
    if ch.isascii() and ch.isalnum():
        return ch
    return f"\\x{{{cp:X}}}"


@dataclass
class _Translation:
    source: str
    word_boundary: bool
    atoms: list[frozenset[int]]


class UnsupportedPattern(ValueError):
    pass


def _translate_seq(
    items: Sequence[tuple[object, object]], flags: int, state: object, out: _Translation
) -> str:
    parts: list[str] = []
    for node in items:
        op, av = node
        if op is _c.LITERAL:
            assert isinstance(av, int)
            if flags & re.IGNORECASE:
                cps = _atom_set(node, flags, state)
                out.atoms.append(cps)
                parts.append(_literal_source(av) if cps == {av} else _class_source(cps))
            else:
                parts.append(_literal_source(av))
        elif op in (_c.NOT_LITERAL, _c.IN):
            cps = _atom_set(node, flags, state)
            out.atoms.append(cps)
            parts.append(_class_source(cps))
        elif op is _c.ANY:
            # Python "." without DOTALL and Rust "." both exclude only "\n".
            parts.append(".")
        elif op in (_c.MAX_REPEAT, _c.MIN_REPEAT):
            lo, hi, sub = av  # type: ignore[misc]
            inner = _translate_seq(sub, flags, state, out)  # type: ignore[arg-type]
            hi_text = "" if hi is _c.MAXREPEAT else str(hi)
            if lo == 0 and hi is _c.MAXREPEAT:
                quant = "*"
            elif lo == 1 and hi is _c.MAXREPEAT:
                quant = "+"
            elif lo == 0 and hi == 1:
                quant = "?"
            elif lo == hi:
                quant = f"{{{lo}}}"
            else:
                quant = f"{{{lo},{hi_text}}}"
            if op is _c.MIN_REPEAT:
                quant += "?"
            parts.append(f"(?:{inner}){quant}")
        elif op is _c.SUBPATTERN:
            group, add_flags, del_flags, sub = av  # type: ignore[misc]
            if add_flags or del_flags:
                raise UnsupportedPattern("inline flags are not supported")
            inner = _translate_seq(sub, flags, state, out)  # type: ignore[arg-type]
            if group is None:
                parts.append(f"(?:{inner})")
            else:
                name = next(
                    (n for n, g in state.groupdict.items() if g == group),  # type: ignore[attr-defined]
                    None,
                )
                parts.append(f"(?P<{name}>{inner})" if name else f"({inner})")
        elif op is _c.BRANCH:
            _, alternatives = av  # type: ignore[misc]
            alts = [
                _translate_seq(alt, flags, state, out)
                for alt in alternatives  # type: ignore[union-attr]
            ]
            parts.append("(?:" + "|".join(alts) + ")")
        elif op is _c.AT:
            if av is _c.AT_BEGINNING or av is _c.AT_BEGINNING_STRING:
                parts.append(r"\A")
            elif av is _c.AT_END:
                # Python "$" also matches before one final "\n". Consuming that
                # newline is equivalent for every caller in this crate: "$" only
                # appears at the very end of a pattern or inside a final group.
                parts.append(r"(?:\n?\z)")
            elif av is _c.AT_END_STRING:
                parts.append(r"\z")
            elif av is _c.AT_BOUNDARY:
                out.word_boundary = True
                parts.append(r"\b")
            else:
                raise UnsupportedPattern(f"unsupported anchor {av}")
        else:
            raise UnsupportedPattern(f"unsupported regex construct {op}")
    return "".join(parts)


def translate(pattern: str, flags: int) -> _Translation:
    parsed = _parser.parse(pattern, flags)
    out = _Translation(source="", word_boundary=False, atoms=[])
    out.source = _translate_seq(list(parsed), parsed.state.flags, parsed.state, out)
    if out.word_boundary:
        _verify_sentinels(pattern, out)
    return out


def _py_word(cp: int) -> bool:
    ch = chr(cp)
    return ch.isalnum() or ch == "_"


def _verify_sentinels(pattern: str, out: _Translation) -> None:
    for atom in out.atoms:
        for cp in _DIVERGENT:
            sentinel = SENTINEL_WORD if _py_word(cp) else SENTINEL_NON_WORD
            if (cp in atom) != (sentinel in atom):
                raise UnsupportedPattern(
                    f"sentinel mapping unsafe for {pattern!r} at U+{cp:04X}"
                )


_DIVERGENT = [
    cp for cp in _CHARS if unicodedata.category(chr(cp)) in _DIVERGENT_CATEGORIES
]

# ---------------------------------------------------------------------------
# Pattern inventory: (Rust const name, Python pattern, flags used by callers)
# ---------------------------------------------------------------------------

I = re.IGNORECASE


_NAME = "A-Za-zäöüÄÖÜß"

# Source of truth for every PHI/overlay pattern the crate matches. These strings
# were moved verbatim from ``lx_anonymizer/regex_patterns.py`` and the private
# patterns of the ported modules; the flags are those the Python callers used.
PATTERNS: tuple[tuple[str, str, int], ...] = (
    ("MULTISPACE_RE", r"\s+", 0),
    ("DATE_8_DIGIT_RE", r"\d{8}", 0),
    ("DATE_DOT_FLEX_RE", r"^\d{1,2}\.\d{1,2}\.\d{2,4}$", 0),
    ("TIME_HH_MM_RE", r"^\d{1,2}:\d{2}$", 0),
    (
        "STRUCTURED_OVERLAY_RE",
        (
            r"(?:\d{1,2}:\d{2}(?::\d{2})?)|(?:\d{4}[-./]\d{1,2}[-./]\d{1,2}|"
            r"\d{1,2}[-./]\d{1,2}[-./]\d{4})|(?:[A-Z]\s*\d{4,}/\d{4})|"
            r"(?:\b[A-Z]\s*\d{5,}\b|\b[A-Z]\d{5,}\b)|(?:\d{8,})|"
            r"(?:\b\d+(?:[.,]\d+)?/\d+(?:[.,]\d+)?\b)"
        ),
        0,
    ),
    ("PATIENT_LINE_RE", r"pat(?:ient|ientin|\.|iont|bien)", I),
    ("EXAMINER_LINE_RE", r"unters\W*arzt", I),
    ("EXAMINATION_LINE_RE", r"unters\.:|u-datum:|eingang\s*am:", I),
    ("REPORT_ENTRY_DATE_RE", r"Eingang am:\s*(\d{2}\.\d{2}\.\d{4})", 0),
    (
        "LLM_TITLE_TOKEN_RE",
        r"\b(?:herrn?|frau|fru|monsieur|madame|dr\.?|prof\.?|professor|ing\.?)\b",
        I,
    ),
    ("LLM_AGE_TOKEN_RE", r"\b\d{1,3}\s*jahre?\b", I),
    (
        "LLM_NARRATIVE_TOKEN_RE",
        r"\b(?:befund|patient|screening|beschwerden|koloskopie|gastroskopie)\b",
        I,
    ),
    ("LONG_NUMBER_RE", r"\b\d{5,}\b", 0),
    (
        "FALLBACK_PATIENT_FULL_RE",
        (
            rf"(?:Patient|Pat|Patientin|Pat\.):?\s*"
            rf"([{_NAME}\-]+)[,\s]+([{_NAME}\-]+)\s+"
            r"(?:geb\.|geboren am|Geb\.Dat\.|geboren):?\s*"
            r"(\d{1,2}\.\d{1,2}\.\d{4})"
            r"(?:.*?(?:Fallnummer|Fallnr\.|Fall\.Nr\.|Fall-Nr):?\s*(\d+))?"
        ),
        I,
    ),
    (
        "FALLBACK_PATIENT_NAME_RE",
        rf"(?:Patient|Pat|Patientin|Pat\.):?\s*([{_NAME}\-]+)[,\s]+([{_NAME}\-]+)",
        I,
    ),
    (
        "FALLBACK_PATIENT_TITLED_NAME_RE",
        rf"(?:Patient|Pat|Patientin|Pat\.):?\s*((?:Dr\.|Prof\.|Herr|Frau)?\s*[{_NAME}\-\s]+)",
        I,
    ),
    ("FRAME_PATIENT_0", rf"Patient[:\s]*([{_NAME}]+)[\s,]*([{_NAME}]+)", I),
    ("FRAME_PATIENT_1", rf"Pat[\.:\s]*([{_NAME}]+)[\s,]*([{_NAME}]+)", I),
    ("FRAME_PATIENT_2", rf"Name[:\s]*([{_NAME}]+)[\s,]*([{_NAME}]+)", I),
    ("FRAME_PATIENT_3", rf"([{_NAME}]{{2,}})\s*,\s*([{_NAME}]{{2,}})", I),
    ("FRAME_PATIENT_4", r"\b([A-Z][a-zäöüß]{2,})\b", I),
    ("FRAME_CASE_0", r"Fall[nr]*[\.:\s]*(\d+)", I),
    ("FRAME_CASE_1", r"Case[:\s]*(\d+)", I),
    ("FRAME_CASE_2", r"Fallnummer[:\s]*(\d+)", I),
    ("FRAME_CASE_3", r"ID[:\s]*(\d+)", I),
    ("FRAME_CASE_4", r"\b([A-Z]\s*\d{2,})\b", I),
    ("FRAME_TIME_0", r"Zeit[:\s]*(\d{1,2}[:.]\d{2}(?:[:.]\d{2})?)", I),
    ("FRAME_TIME_1", r"Time[:\s]*(\d{1,2}[:.]\d{2}(?:[:.]\d{2})?)", I),
    ("FRAME_TIME_2", r"(\d{1,2}[:.]\d{2}(?:[:.]\d{2})?)", I),
    ("FRAME_EXAMINER_0", rf"Arzt[:\s]*([{_NAME}\s\-\.]{{3,50}})(?:\s|$)", I),
    ("FRAME_EXAMINER_1", rf"Dr[\.:\s]+([{_NAME}\s\-\.]{{3,50}})(?:\s|$)", I),
    ("FRAME_EXAMINER_2", rf"Untersucher[:\s]*([{_NAME}\s\-\.]{{3,50}})(?:\s|$)", I),
    ("FRAME_EXAMINER_3", rf"Examiner[:\s]*([{_NAME}\s\-\.]{{3,50}})(?:\s|$)", I),
    ("FRAME_GENDER_0", r"\b(männlich|weiblich|male|female|m|f|w)\b", I),
    (
        "DOB_LABEL_BEFORE_DATE_RE",
        r"(?:\bDOB|\bgeb(?:oren)?|Geb\.Dat(?:um)?|Geburtsdatum)\s*[.:\-]?\s*$",
        I,
    ),
    (
        "EXAM_LABEL_BEFORE_DATE_RE",
        r"(?:\bDatum|\bDate|\bUntersuchung|\bExam(?:ination)?)\s*[.:\-]?\s*$",
        I,
    ),
    ("TIME_AFTER_DATE_RE", r"^\s+\d{1,2}[:.]\d{2}(?:[:.]\d{2})?", 0),
    ("GERMAN_DATE_SEPARATOR", r"\s*[.\-/]\s*|\s+", 0),
    (
        "EXAMINATION_FORMAT_1",
        (
            r"Unters\.:\s*([\w\s\.]+),\s*([\w\s]+)\s*U-datum:\s*"
            r"(\d{2}\.\d{2}\.\d{4})\s*(\d{2}:\d{2})"
        ),
        0,
    ),
    ("REMOVE_TITLES", r"(Dr\. med\. |Dr\. |Prof\.)", 0),
)


def _inventory() -> list[tuple[str, str, int]]:
    return list(PATTERNS)


def _rust_str(text: str) -> str:
    return 'r##"' + text + '"##'


def _emit_ranges(name: str, ranges: list[tuple[int, int]], doc: str) -> str:
    body = ",\n".join(f"    (0x{lo:X}, 0x{hi:X})" for lo, hi in ranges)
    return f"/// {doc}\npub(crate) const {name}: &[(u32, u32)] = &[\n{body},\n];\n"


def generate() -> str:
    out: list[str] = [
        "// @generated by rust/crates/lx-dicom-text/tools/gen_python_parity.py",
        (
            f"// Python {sys.version_info.major}.{sys.version_info.minor}, "
            f"Unicode {unicodedata.unidata_version}. Do not edit by hand."
        ),
        "",
        "#![allow(clippy::unreadable_literal)]",
        "",
        "use crate::pyre::PatternSpec;",
        "",
        f"pub(crate) const SENTINEL_WORD: char = '\\u{{{SENTINEL_WORD:X}}}';",
        f"pub(crate) const SENTINEL_NON_WORD: char = '\\u{{{SENTINEL_NON_WORD:X}}}';",
        "",
    ]
    space = _single_char_set(re.compile(r"\s"))
    word = _single_char_set(re.compile(r"\w"))
    digit = _single_char_set(re.compile(r"\d"))
    if space != {cp for cp in _CHARS if chr(cp).isspace()}:
        raise AssertionError("re \\s differs from str.isspace")
    if word != {cp for cp in _CHARS if _py_word(cp)}:
        raise AssertionError("re \\w differs from str.isalnum or '_'")
    out.append(
        _emit_ranges("PY_SPACE", _ranges(space), "Python `str.isspace` / `re` `\\s`.")
    )
    out.append(_emit_ranges("PY_WORD", _ranges(word), "Python `re` `\\w`."))
    zeros = sorted(cp for cp in digit if unicodedata.decimal(chr(cp)) == 0)
    if any(
        unicodedata.decimal(chr(cp)) != cp - max(z for z in zeros if z <= cp)
        for cp in digit
    ):
        raise AssertionError("decimal digits are not in contiguous blocks of ten")
    out.append(
        "/// First code point (value 0) of every Python decimal-digit block (`\\d`).\n"
        "pub(crate) const PY_DECIMAL_ZEROS: &[u32] = &[\n"
        + "".join(f"    0x{cp:X},\n" for cp in zeros)
        + "];\n"
    )
    alpha = {cp for cp in _CHARS if chr(cp).isalpha()}
    out.append(_emit_ranges("PY_ALPHA", _ranges(alpha), "Python `str.isalpha`."))
    cased = {cp for cp in _CHARS if _sre.unicode_iscased(cp)}
    out.append(
        _emit_ranges(
            "PY_RE_CASED",
            _ranges(cased),
            "`_sre.unicode_iscased` (IGNORECASE literals).",
        )
    )
    lower_pairs = [
        (cp, _sre.unicode_tolower(cp))
        for cp in _CHARS
        if _sre.unicode_tolower(cp) != cp
    ]
    out.append(
        "/// `_sre.unicode_tolower` (Python's simple lowercase) where it is not the identity.\n"
        "pub(crate) const PY_RE_LOWER: &[(u32, u32)] = &[\n"
        + "".join(f"    (0x{a:X}, 0x{b:X}),\n" for a, b in lower_pairs)
        + "];\n"
    )
    lt = [cp for cp in _CHARS if unicodedata.category(chr(cp)) == "Lt"]
    out.append(
        "/// Titlecase letters (category Lt), used by `str.istitle`/`isupper`/`islower`.\n"
        "pub(crate) const PY_TITLECASE_LETTERS: &[u32] = &[\n"
        + "".join(f"    0x{cp:X},\n" for cp in lt)
        + "];\n"
    )
    title_map = [
        (cp, chr(cp).title()) for cp in _CHARS if chr(cp).title() != chr(cp).upper()
    ]
    out.append(
        "/// Characters whose Python `str.title()` mapping differs from `upper()`.\n"
        "pub(crate) const PY_TITLE_EXCEPTIONS: &[(u32, &str)] = &[\n"
        + "".join(
            f'    (0x{cp:X}, "{"".join(f"\\u{{{ord(c):X}}}" for c in t)}"),\n'
            for cp, t in title_map
        )
        + "];\n"
    )
    casefold = [
        (cp, chr(cp).casefold())
        for cp in _CHARS
        if chr(cp).casefold() != chr(cp).lower()
    ]
    out.append(
        "/// Characters whose Python `str.casefold()` differs from `str.lower()`.\n"
        "pub(crate) const PY_CASEFOLD_EXCEPTIONS: &[(u32, &str)] = &[\n"
        + "".join(
            f'    (0x{cp:X}, "{"".join(f"\\u{{{ord(c):X}}}" for c in t)}"),\n'
            for cp, t in casefold
        )
        + "];\n"
    )
    extra = sorted(_casefix._EXTRA_CASES.items())  # pyright: ignore[reportPrivateUsage]
    out.append(
        "/// `re._casefix._EXTRA_CASES`: IGNORECASE equivalences beyond simple lowercase.\n"
        "pub(crate) const PY_IGNORECASE_EXTRA: &[(u32, &[u32])] = &[\n"
        + "".join(
            f"    (0x{k:X}, &[{', '.join(f'0x{v:X}' for v in vs)}]),\n"
            for k, vs in extra
        )
        + "];\n"
    )
    names = [name for name, _, _ in _inventory()]
    out.append(
        "/// Every generated pattern (compile check in tests).\n"
        "#[cfg(test)]\n"
        "pub(crate) const ALL_PATTERNS: &[&PatternSpec] = &[\n"
        + "".join(f"    &{name},\n" for name in names)
        + "];\n"
    )
    for name, pattern, flags in _inventory():
        tr = translate(pattern, flags)
        min_width = _parser.parse(pattern, flags).getwidth()[0]
        out.append(
            f"/// Python: `{pattern}`{' (IGNORECASE)' if flags & re.IGNORECASE else ''}\n"
            f"pub(crate) const {name}: PatternSpec = PatternSpec {{\n"
            f'    name: "{name}",\n'
            f"    source: {_rust_str(tr.source)},\n"
            f"    word_boundary: {'true' if tr.word_boundary else 'false'},\n"
            f"    can_match_empty: {'true' if min_width == 0 else 'false'},\n"
            "};\n"
        )
    return "\n".join(out)


def verify_ignorecase_model() -> None:
    """Exhaustively check the IGNORECASE literal model used by ``src/pyunicode.rs``."""
    extra = _casefix._EXTRA_CASES  # pyright: ignore[reportPrivateUsage]
    lower = _sre.unicode_tolower
    inverse: dict[int, set[int]] = {}
    for cp in _CHARS:
        inverse.setdefault(lower(cp), set()).add(cp)
    for av in _CHARS:
        if not _sre.unicode_iscased(av):
            continue
        lo = lower(av)
        allowed = {lo, *extra.get(lo, ())}
        expected = frozenset(cp for key in allowed for cp in inverse.get(key, ()))
        actual = _single_char_set(re.compile(re.escape(chr(av)), re.IGNORECASE))
        if actual != expected:
            raise AssertionError(f"IGNORECASE model differs for U+{av:04X}")


def main(argv: Sequence[str]) -> int:
    if "--verify" in argv:
        verify_ignorecase_model()
    text = generate()
    if "--check" in argv:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
        if current != text:
            print(f"{OUTPUT} is stale; rerun {Path(__file__).name}", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
