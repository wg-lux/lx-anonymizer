"""Golden parity cases for the native OCR text-quality functions.

The expected values were captured from the removed pure-Python bodies
(``_py_normalize_ocr_text`` and friends in ``ocr_frame_tesserocr``), which were
the reference implementation. The native extension is now the only
implementation and must reproduce them exactly.
"""

from collections.abc import Callable

import pytest

from lx_anonymizer import _lx_anonymizer_native as native
from lx_anonymizer._native import (
    available_native_capabilities,
    require_native_capabilities,
)
from lx_anonymizer.ocr.ocr_frame_tesserocr import TesseOCRFrameProcessor

NormalizeFn = Callable[[str], str]

_PROCESSOR = TesseOCRFrameProcessor
NORMALIZE_IMPLEMENTATIONS: dict[str, NormalizeFn] = {
    "native": native.normalize_ocr_text,
    "facade": _PROCESSOR._normalize_ocr_text,  # pyright: ignore[reportPrivateUsage]
}
IS_GIBBERISH_IMPLEMENTATIONS: dict[str, Callable[[str], bool]] = {
    "native": native.is_gibberish,
    "facade": _PROCESSOR._is_gibberish,  # pyright: ignore[reportPrivateUsage]
}
GIBBERISH_SCORE_IMPLEMENTATIONS: dict[str, Callable[[str], float]] = {
    "native": native.gibberish_score,
    "facade": _PROCESSOR._gibberish_score,  # pyright: ignore[reportPrivateUsage]
}
STRUCTURED_IMPLEMENTATIONS: dict[str, Callable[[str], bool]] = {
    "native": native.looks_structured_overlay_text,
    "facade": _PROCESSOR._looks_structured_overlay_text,  # pyright: ignore[reportPrivateUsage]
}


NORMALIZE_CASES: list[tuple[str, str]] = [
    ("", ""),
    ("Patient:::   Müller", "Patient: Müller"),
    # Decomposed umlauts from OCR are composed (NFC) before filtering.
    ("Müller", "Müller"),
    ("Müller", "Müller"),
    ("ÄÖÜ", "ÄÖÜ"),
    ("été", "été"),
    ("ẍy", "ẍy"),
    ("E 15702/2024  09:53:32", "E 15702/2024 09:53:32"),
    ("abc....,,,:::", "abc."),
    ("abc.,;:abc", "abc.abc"),
    ("..,,", "."),
    ("Ä Ö Ü ä ö ü ß", "Ä Ö Ü ä ö ü ß"),
    ("Name: Groß, Jürgen", "Name: Groß, Jürgen"),
    ("Dr. Ölz 1:2", "Dr. Ölz 1:2"),
    # Python ``\w`` keeps every letter and number, including No and Nl.
    ("①②", "①②"),
    ("Ⅻ ok", "Ⅻ ok"),
    ("a_b", "a_b"),
    ("ÅÆ×÷", "ÅÆ"),
    ("€ 12,50 €", "12,50"),
    # Python ``\s`` and ``str.strip`` include U+001C..U+001F.
    ("a\x1cb  c\x1f", "a\x1cb c"),
    ("\x1c\x1c", ""),
    ("  x  y  ", "x y"),
    ("\t\nline\r\n", "line"),
]

# OCR_ALLOWED_TEXT_RE is ``[^\w\s.,:;/-ÄÖÜäöüß]``: ``/-Ä`` is the range
# U+002F..U+00C4, not a literal hyphen. The user confirmed the range is
# intentional, so these cases pin it exactly at both ends.
ALLOWED_RANGE_CASES: list[tuple[str, str]] = [
    ("<=>?@[\\]^_{|}~", "<=>?@[\\]^_{|}~"),
    ("¬°±²µÀÄ", "¬°±²µÀÄ"),
    ("/", "/"),
    ("Ä", "Ä"),
    # Directly below the range start and the literal hyphen are removed.
    ("a-b", "ab"),
    ("a.b", "a.b"),
    ("x.y", "x.y"),
    ("!\"#$%&'()*+-", ""),
    # Directly above the range end: Å is kept only because it is a letter,
    # × (U+00D7) and ÷ (U+00F7) are removed.
    ("Å", "Å"),
    ("×", ""),
    ("äöüß -- ok", "äöüß ok"),
]

# (text, is_gibberish, gibberish_score, looks_structured_overlay_text)
GIBBERISH_CASES: list[tuple[str, bool, float, bool]] = [
    ("", True, 1.0, False),
    ("a", True, 0.0, False),
    ("ab", True, 0.0, False),
    ("Patient Müller", False, 0.0, False),
    ("Müller", False, 0.19999999999999998, False),
    ("##@@", True, 1.0, False),
    ("09:53:32", False, 0.6, True),
    ("E 15702/2024", False, 0.6, True),
    ("zzzx qwrty", True, 0.25, False),
    # The loose structured check accepts any standalone run of 4+ digits; the
    # strict check inside is_gibberish does not.
    ("2024", True, 0.6, True),
    ("ID 4567", False, 0.15, True),
    ("12.03.2024", False, 0.6, True),
    ("2024-03-12", False, 0.6, True),
    ("A 12345/2024", False, 0.6, True),
    ("Z123456", False, 0.6, True),
    ("Z 123456", False, 0.6, True),
    ("1/2", False, 0.6, True),
    ("3,5/7", False, 0.6, True),
    ("12345678", False, 0.6, True),
    ("a\x1cb\x1dc", False, 0.32000000000000006, False),
    ("abcdefghijklmnopqrstuvwxyz\x1c\x1c\x1c", False, 0.08275862068965517, False),
    ("E\x1c15702/2024", False, 0.6666666666666666, True),
    ("Z\x1c123456", False, 0.7, True),
    ("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa b", True, 0.0, False),
    ("ẍy", True, 0.7166666666666667, False),
    ("Ⅻ ok", False, 0.2, False),
    ("a_b", False, 0.4666666666666667, False),
    ("hello world", False, 0.0, False),
    ("Größe Übel", False, 0.0, False),
]


@pytest.mark.parametrize("implementation", sorted(NORMALIZE_IMPLEMENTATIONS))
@pytest.mark.parametrize(("text", "expected"), NORMALIZE_CASES + ALLOWED_RANGE_CASES)
def test_normalize_ocr_text_matches_golden(
    implementation: str, text: str, expected: str
) -> None:
    assert NORMALIZE_IMPLEMENTATIONS[implementation](text) == expected


@pytest.mark.parametrize("implementation", sorted(IS_GIBBERISH_IMPLEMENTATIONS))
@pytest.mark.parametrize(
    ("text", "is_gibberish", "score", "structured"), GIBBERISH_CASES
)
def test_gibberish_and_structured_match_golden(
    implementation: str,
    text: str,
    is_gibberish: bool,
    score: float,
    structured: bool,
) -> None:
    assert IS_GIBBERISH_IMPLEMENTATIONS[implementation](text) is is_gibberish
    assert GIBBERISH_SCORE_IMPLEMENTATIONS[implementation](text) == score
    assert STRUCTURED_IMPLEMENTATIONS[implementation](text) is structured


@pytest.mark.parametrize(
    ("text", "conf", "expected"),
    [
        ("Patient Müller", 87.5, (0, 0, 0.0, -87.5, -14)),
        ("09:53:32", 92.0, (0, 0, 0.6, -92.0, -8)),
        ("", 0.0, (1, 0, 1.0, -0.0, 0)),
        ("##@@", 30.0, (0, 1, 1.0, -30.0, -4)),
        ("Müller", 50.0, (0, 0, 0.19999999999999998, -50.0, -7)),
    ],
)
def test_candidate_rank_matches_golden(
    text: str, conf: float, expected: tuple[int, int, float, float, int]
) -> None:
    assert native.candidate_rank(text, conf) == expected
    processor = TesseOCRFrameProcessor.__new__(TesseOCRFrameProcessor)
    assert processor._candidate_rank(text, conf) == expected  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    "function",
    [
        native.normalize_ocr_text,
        native.is_gibberish,
        native.gibberish_score,
        native.looks_structured_overlay_text,
    ],
)
@pytest.mark.parametrize("value", [None, 123, b"bytes", ["text"]])
def test_text_functions_reject_non_str(
    function: Callable[[str], object], value: object
) -> None:
    with pytest.raises(TypeError):
        function(value)  # pyright: ignore[reportArgumentType]


@pytest.mark.parametrize("conf", [float("nan"), float("inf"), float("-inf")])
def test_candidate_rank_rejects_non_finite_confidence(conf: float) -> None:
    with pytest.raises(native.NativeValidationError):
        native.candidate_rank("Patient", conf)


@pytest.mark.parametrize(
    ("snippet", "candidates", "threshold", "expected"),
    [
        (
            "Patient John Doe",
            ["Patlent John Doe", "Procedure Notes", "Random Value"],
            0.5,
            "Patlent John Doe",
        ),
        ("Müller", ["Mueller", "Müller", "Miller"], 0.7, "Müller"),
        ("Müller", ["Zzz"], 0.7, None),
        ("abc", [], 0.7, None),
        # Ties keep the first candidate (Python ``ratio > best_ratio``).
        ("abc", ["abc", "abc"], 0.0, "abc"),
    ],
)
def test_fuzzy_match_best(
    snippet: str, candidates: list[str], threshold: float, expected: str | None
) -> None:
    best_match, ratio = native.fuzzy_match_best(snippet, candidates, threshold)
    assert best_match == expected
    assert 0.0 <= ratio <= 1.0
    if expected is not None:
        assert ratio >= threshold


def test_fuzzy_match_best_tie_returns_first_candidate_object() -> None:
    best_match, ratio = native.fuzzy_match_best("ab", ["ax", "xb", "ab"], 0.0)
    assert (best_match, ratio) == ("ab", 1.0)
    best_match, _ = native.fuzzy_match_best("ab", ["ac", "ad"], 0.0)
    assert best_match == "ac"


@pytest.mark.parametrize(
    "threshold", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")]
)
def test_fuzzy_match_best_rejects_invalid_threshold(threshold: float) -> None:
    with pytest.raises(native.NativeValidationError):
        native.fuzzy_match_best("abc", ["abc"], threshold)


def test_fuzzy_match_best_rejects_non_str_candidates() -> None:
    with pytest.raises(TypeError):
        native.fuzzy_match_best("abc", [1, 2], 0.5)  # pyright: ignore[reportArgumentType]


def test_native_capability_contract_fails_closed_for_missing_requirement() -> None:
    capabilities = available_native_capabilities()
    require_native_capabilities(capabilities)

    with pytest.raises(RuntimeError, match="capability_that_does_not_exist"):
        require_native_capabilities({"capability_that_does_not_exist"})
