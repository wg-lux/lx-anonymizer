"""Golden parity tests for the PHI regex/text engine (Rust port, phase 2).

Every expectation was recorded from the pure-Python implementation before its
body moved to ``lx-dicom-text``. The tests only use public facades so they keep
passing unchanged after the swap. Cases deliberately cover German umlauts,
``ß``/``ẞ`` under IGNORECASE, Python-only whitespace (``\\x1c``..``\\x1f``),
non-ASCII decimal digits and every lookaround/backreference rewrite.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date

import pytest

from lx_anonymizer.anonymization import text_anonymizer as ta
from lx_anonymizer.ner.frame_metadata_extractor import FrameMetadataExtractor
from lx_anonymizer.ner.spacy_extractor import ExaminationDataExtractor, clean_date_value
from lx_anonymizer.ner.spacy_ner_fallback import extract_patient_info_from_text
from lx_anonymizer.sensitive_meta_interface import SensitiveMetaResolutionError

_FRAME_KEYS = (
    "first_name",
    "last_name",
    "dob",
    "casenumber",
    "examination_date",
    "examination_time",
    "examiner_first_name",
    "examiner_last_name",
    "gender",
)


def _frame(text: str) -> dict[str, object]:
    meta = FrameMetadataExtractor().extract_metadata_from_frame_text(text)
    return {key: meta.get(key) for key in _FRAME_KEYS if meta.get(key) is not None}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Patient: Müller, Jörg geb. 01.02.1980 Fall 12345 Datum: 03.04.2020 10:15 männlich",
            {
                "first_name": "Jörg",
                "last_name": "Müller",
                "dob": "1980-02-01",
                "casenumber": "12345",
                "examination_date": "2020-04-03",
                "gender": "male",
            },
        ),
        (
            "Pat. Groß Änne  DOB 3/4/1975  ID: 778899  weiblich",
            {
                "first_name": "Groß",
                "last_name": "Änne",
                "dob": "1975-04-03",
                "casenumber": "778899",
                "gender": "female",
            },
        ),
        (
            # ẞ matches [a-zäöüß] under IGNORECASE.
            "Name: STRAẞE Ute 12.03.85 Untersucher: Hans Meier",
            {
                "first_name": "STRAẞE",
                "last_name": "Ute",
                "dob": "1985-03-12",
                "examiner_first_name": "Hans",
                "examiner_last_name": "Meier",
                "gender": "unknown",
            },
        ),
        (
            "Meier, Anna  05.06.2021 14:30  Fallnr 4711",
            {
                "first_name": "Anna",
                "last_name": "Meier",
                "casenumber": "4711",
                "examination_date": "2021-06-05",
                "gender": "unknown",
            },
        ),
        (
            "Dr. Hans-Peter Schmidt 01.01.2020",
            {
                "first_name": "Hans",
                "last_name": "unknown",
                "dob": "2020-01-01",
                "examiner_first_name": "Hans-Peter",
                "examiner_last_name": "Schmidt",
                "gender": "unknown",
            },
        ),
        (
            "Examiner: A B C D",
            {"first_name": "Examiner", "last_name": "unknown", "gender": "unknown"},
        ),
        (
            # Python \s contains \x1c..\x1f (date scanner, both separators).
            "12\x1c03\x1f2020 Patientin Özdemir",
            {
                "first_name": "in",
                "last_name": "Özdemir",
                "dob": "2020-03-12",
                "gender": "unknown",
            },
        ),
        (
            # Python \d contains Arabic-Indic and fullwidth digits.
            "١٢.٠٣.٢٠٢٠ geb. ０１.０２.１９８０",
            {
                "first_name": "geb",
                "last_name": "unknown",
                "dob": "1980-02-01",
                "examination_date": "2020-03-12",
                "gender": "unknown",
            },
        ),
        (
            # Decomposed ü: U+0308 is not a Python word character, so \b
            # precedes "ller".
            "Müller 01.02.1980 03.04.2020",
            {
                "first_name": "ller",
                "last_name": "unknown",
                "dob": "1980-02-01",
                "examination_date": "2020-04-03",
                "gender": "unknown",
            },
        ),
        (
            "Case: 991 Arzt: Prof. Ina Weiß",
            {
                "first_name": "Case",
                "last_name": "unknown",
                "casenumber": "991",
                "examiner_first_name": "Prof.",
                "examiner_last_name": "Ina Weiß",
                "gender": "unknown",
            },
        ),
        (
            "Datum 31.02.2020 DOB 29.02.2024",
            {
                "first_name": "Datum",
                "last_name": "unknown",
                "dob": "2024-02-29",
                "gender": "unknown",
            },
        ),
        (
            "geb 01.02.0000 und 1.2.020 und 1.2.0999",
            {
                "first_name": "geb",
                "last_name": "unknown",
                "dob": "2000-02-01",
                "examination_date": "2020-02-01",
                "gender": "unknown",
            },
        ),
        (
            "female F w",
            {"first_name": "female", "last_name": "unknown", "gender": "female"},
        ),
        (
            "Pat:   Ärger   ,   Übel  ",
            {"first_name": "Übel", "last_name": "Ärger", "gender": "unknown"},
        ),
        (
            "kein Treffer hier",
            {"first_name": "kein", "last_name": "unknown", "gender": "unknown"},
        ),
        (
            "   \x1c ",
            {"first_name": "unknown", "last_name": "unknown", "gender": "unknown"},
        ),
        ("", {"first_name": "unknown", "last_name": "unknown", "gender": "unknown"}),
        (
            # İ/ı match [A-Za-z] under IGNORECASE; "ç" does not.
            "Herr Kılıç, İsmail Zeit 23:59",
            {
                "first_name": "Herr",
                "last_name": "unknown",
                "examination_time": "23:59:00",
                "gender": "unknown",
            },
        ),
        (
            # ſ (long s) and the Kelvin sign fold into [A-Za-z].
            "Patient ſchön Kelvin K",
            {"first_name": "ſchön", "last_name": "Kelvin", "gender": "unknown"},
        ),
    ],
)
def test_frame_metadata_golden(text: str, expected: dict[str, object]) -> None:
    assert _frame(text) == expected


@pytest.mark.parametrize(
    ("date_text", "expected"),
    [
        ("12.03.1985", "1985-03-12"),
        ("1.2.23", "2023-02-01"),
        ("1.2.68", "2068-02-01"),
        ("1.2.69", "1969-02-01"),
        ("1.2.50", "2050-02-01"),
        ("31.12.49", "2049-12-31"),
        ("12 . 03 . 2020", "2020-03-12"),
        ("12/03/2020", "2020-03-12"),
        ("12-03-2020", "2020-03-12"),
        ("1.2.0999", "0999-02-01"),
        ("29.2.2024", "2024-02-29"),
        ("29.2.2023", None),
        ("31.4.2020", None),
        ("13.13.2020", None),
        ("1.2.123", None),
        ("1.2.0000", "2000-02-01"),
        ("1.2.020", "2020-02-01"),
        ("１.２.２０２０", "2020-02-01"),
        ("٠١.٠٢.٢٠٢٠", "2020-02-01"),
        ("１.２.１８９９", None),
    ],
)
def test_frame_date_parsing_golden(date_text: str, expected: str | None) -> None:
    """Pins the dateparser replacement (German D.M.Y, pivots, fallback)."""
    assert _frame(f"DOB {date_text}").get("dob") == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Backreference (?P=separator): mixed separators are not one date.
        ("Datum 12.03/2020", None),
        # Lookbehind (?<!\d) and lookahead (?!\d).
        ("Datum 112.03.2020", None),
        ("Datum 12.03.20201", None),
        ("Datum x12.03.20y", "2020-03-12"),
    ],
)
def test_frame_date_scanner_lookarounds(text: str, expected: str | None) -> None:
    meta = _frame(text)
    assert meta.get("examination_date", meta.get("dob")) == expected


def test_frame_time_rejected_by_sensitive_meta_raises() -> None:
    with pytest.raises(SensitiveMetaResolutionError):
        FrameMetadataExtractor().extract_metadata_from_frame_text(
            "Zeit: 9:05 Datum: 1.2.23"
        )


@pytest.mark.parametrize(
    ("meta", "sensitive", "complete"),
    [
        ({}, False, False),
        ({"first_name": "A", "last_name": "B", "dob": "x"}, True, True),
        (
            {
                "first_name": "A",
                "last_name": "B",
                "casenumber": "1",
                "examination_date": "d",
            },
            True,
            True,
        ),
        ({"last_name": "B", "dob": "x", "casenumber": "1"}, True, True),
        ({"first_name": "n/a", "last_name": "B", "dob": "x"}, True, False),
        ({"first_name": "Unbekannt\x1c"}, False, False),
        ({"gender": "-"}, False, False),
        ({"gender": 0}, True, False),
        ({"casenumber": " none "}, False, False),
        ({"dob": date(2000, 1, 1)}, True, False),
    ],
)
def test_frame_sensitivity_flags(
    meta: Mapping[str, object], sensitive: bool, complete: bool
) -> None:
    extractor = FrameMetadataExtractor()
    assert extractor.is_sensitive_content(meta) is sensitive
    assert extractor.is_complete(meta) is complete


def test_merge_metadata_orders_dates() -> None:
    merged = FrameMetadataExtractor().merge_metadata(
        {"dob": "1980-02-01"}, {"examination_date": "2020-01-01"}
    )
    assert (merged["dob"], merged["examination_date"]) == ("1980-02-01", "2020-01-01")


@pytest.mark.parametrize(
    ("existing", "new"),
    [
        ({"dob": "2020-01-01"}, {"examination_date": "01.02.1980"}),
        ({}, {"dob": "3.4.2020", "examination_date": "1.2.1990"}),
    ],
)
def test_merge_metadata_rejects_non_iso_dates(
    existing: Mapping[str, object], new: Mapping[str, object]
) -> None:
    with pytest.raises(SensitiveMetaResolutionError):
        FrameMetadataExtractor().merge_metadata(existing, new)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Patientin: Groß, Änne geb. 01.02.1980 Fallnummer: 4711",
            {
                "first_name": "Änne",
                "last_name": "Groß",
                "dob": "1980-02-01",
                "gender": "female",
                "casenumber": "4711",
            },
        ),
        (
            "Patient: Meier-Lüdenscheidt, Hans geboren am 3.4.1955 bla Fall-Nr: 12",
            {
                "first_name": "Hans",
                "last_name": "Meier-Lüdenscheidt",
                "dob": "1955-04-03",
                "gender": "male",
                "casenumber": "12",
            },
        ),
        (
            "Pat. Müller Hans",
            {
                "first_name": "Hans",
                "last_name": "Müller",
                "dob": None,
                "gender": None,
                "casenumber": None,
            },
        ),
        (
            "Pat: Meier, Udo geb. 31.02.1980",
            {
                "first_name": "Udo",
                "last_name": "Meier",
                "dob": None,
                "gender": None,
                "casenumber": None,
            },
        ),
        (
            "Patient Dr. Hans Peter Wolf",
            {
                "first_name": "Dr",
                "last_name": "ient",
                "dob": None,
                "gender": None,
                "casenumber": None,
            },
        ),
        (
            "PATIENTIN: STRAẞE, ÜTE GEB. 01.01.1999",
            {
                "first_name": "ÜTE",
                "last_name": "STRAẞE",
                "dob": "1999-01-01",
                "gender": None,
                "casenumber": None,
            },
        ),
        (
            "Patient:\x1cKern\x1dUdo",
            {
                "first_name": "Udo",
                "last_name": "Kern",
                "dob": None,
                "gender": None,
                "casenumber": None,
            },
        ),
        ("Patient: Einzel", None),
        ("nichts", None),
        ("", None),
    ],
)
def test_patient_fallback_golden(text: str, expected: dict[str, object] | None) -> None:
    result = extract_patient_info_from_text(text)
    assert (dict(result) if result is not None else None) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("01.02.2020", "2020-02-01"),
        ("1.2.2020", "2020-02-01"),
        ("01 02 2020", "2020-02-01"),
        ("01\x1c02\x1f2020", "2020-02-01"),
        ("01022020", "2020-02-01"),
        ("31022020", None),
        ("01.02.85", "1985-02-01"),
        ("01.02.68", "2068-02-01"),
        ("01.02.0099", "1999-02-01"),
        ("01.02.0999", "999-02-01"),
        ("01.02.0000", None),
        ("  01.02.2020  ", "2020-02-01"),
        ("01.02.2020x", None),
        ("٠١.٠٢.٢٠٢٠", None),
        ("1٠.02.2020", "2020-02-10"),
        ("29.02.2023", None),
        ("29.02.24", "2024-02-29"),
        ("1.13.2020", None),
        ("", None),
        ("garbage", None),
    ],
)
def test_clean_date_value_golden(value: str, expected: str | None) -> None:
    assert clean_date_value(value) == expected


@pytest.fixture(scope="module")
def examination_extractor() -> ExaminationDataExtractor:
    return ExaminationDataExtractor()


@pytest.mark.parametrize(
    ("line", "remove_titles", "expected"),
    [
        (
            "1. Unters.: Dr. Meier, Hans U-datum: 03.04.2020 10:15",
            True,
            ("Meier", "Hans", "2020-04-03", "10:15"),
        ),
        (
            "1. Unters.: Dr. Meier, Hans U-datum: 03.04.2020 10:15",
            False,
            ("Dr. Meier", "Hans", "2020-04-03", "10:15"),
        ),
        (
            "Unters.: Prof. Dr. Groß, Ännchen U-datum: 31.02.2020 08:00",
            True,
            ("Groß", "Ännchen", None, "08:00"),
        ),
        ("Eingang am: 03.04.2020", True, ("", "", "2020-04-03", "")),
        ("Eingang am: 31.04.2020", True, ("", "", None, "")),
    ],
)
def test_examination_line_parsers(
    examination_extractor: ExaminationDataExtractor,
    line: str,
    remove_titles: bool,
    expected: tuple[str, str, str | None, str],
) -> None:
    info = examination_extractor.extract_examination_info(
        line, remove_examiner_titles=remove_titles
    )
    assert info is not None
    assert (
        info["examiner_last_name"],
        info["examiner_first_name"],
        info["examination_date"],
        info["examination_time"],
    ) == expected


def test_examination_line_without_marker(
    examination_extractor: ExaminationDataExtractor,
) -> None:
    assert examination_extractor.extract_examination_info("nothing here") is None


def test_replace_umlauts_keeps_sharp_s() -> None:
    assert ta.replace_umlauts("Müßig ÄÖÜäö ẞ") == "Mueßig AEOEUEaeoe ẞ"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Dr. med. Hans", "Hans"),
        ("Prof.Dr. Weiß", "Weiß"),
        ("Dr.med. X", "Dr.med. X"),
        ("Dr. Dr. med. Y", "Y"),
    ],
)
def test_remove_titles(name: str, expected: str) -> None:
    assert ta.remove_titles(name) == expected


@pytest.mark.parametrize(
    ("flags", "leading", "trailing"),
    [
        (["FLAG"], "b FLAG\nc", "a\nb FLAG"),
        (["x"], "a\nb FLAG\nc", "a\nb FLAG\nc"),
        ([], "a\nb FLAG\nc", "a\nb FLAG\nc"),
        ([""], "a\nb FLAG\nc", "a"),
    ],
)
def test_cutoffs(flags: list[str], leading: str, trailing: str) -> None:
    text = "a\nb FLAG\nc"
    assert ta.cutoff_leading_text(text, flags) == leading
    assert ta.cutoff_trailing_text(text, flags) == trailing


_ANON_META = {
    "first_name": "Jörg",
    "last_name": "Müller",
    "dob": "1980-02-01",
    "examination_date": "2020-04-03",
    "examiner_first_name": "Hans",
    "examiner_last_name": "Groß",
    "casenumber": "4711",
    "pdf_hash": "abc",
}
_ANON_TEXT = (
    "Patient JÖRG MÜLLER, geb. 01.02.1980 (1980-02-01), müller-lüdenscheidt\n"
    "Untersuchung 03.04.2020 durch Dr. Hans GROSS / Groß / STRAẞE\n"
    "Fall 12345678\nmüllerin Jörg-Müller"
)


def test_anonymize_text_golden() -> None:
    assert ta.anonymize_text(_ANON_TEXT, _ANON_META) == (
        "Patient THILO RUST, geb. 03.01.1977 (1977-01-03), rust-lüdenscheidt\n"
        "Untersuchung 12.04.2020 durch Dr. Muharrem GROSS / Gertz / STRAẞE\n"
        "Fall 79525319\nmüllerin Thilo Rust"
    )


def test_anonymize_text_with_canonical_pseudonym() -> None:
    assert ta.anonymize_text(
        _ANON_TEXT,
        _ANON_META,
        patient_pseudonym=("Max", "Mustermann"),
        anonymize_dates=False,
    ) == (
        "Patient MAX MUSTERMANN, geb. 01.02.1980 (1980-02-01), mustermann-lüdenscheidt\n"
        "Untersuchung 03.04.2020 durch Dr. Thilo GROSS / Rust / STRAẞE\n"
        "Fall 79525319\nmüllerin Max Mustermann"
    )


def test_anonymize_text_cutoffs_and_date_format() -> None:
    assert (
        ta.anonymize_text(
            "Kopf\nBEGIN\nPatient Müller\nENDE\nFuss",
            {"last_name": "Müller"},
            apply_cutoffs=True,
            upper_cut_off_flags=["BEGIN"],
            lower_cut_off_flags=["ENDE"],
        )
        == "BEGIN\nPatient Faust\nENDE"
    )
    assert (
        ta.anonymize_text(
            "am 03/04/20 und 2020-04-03",
            {"examination_date": "2020-04-03"},
            text_date_format="%d/%m/%y",
        )
        == "am 08/03/20 und 2020-03-08"
    )


def test_anonymize_text_empty_text_is_returned() -> None:
    assert ta.anonymize_text("", _ANON_META) == ""
