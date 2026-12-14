import random
from collections.abc import Mapping, Sequence
from datetime import date
from hashlib import sha256

from faker import Faker
from lx_dtypes.models.contracts.text_anonymization import TextAnonymizationMeta

from lx_anonymizer._native import native
from lx_anonymizer.regex_patterns import ISO_DATE_RE
from lx_anonymizer.setup.custom_logger import get_logger

logger = get_logger(__name__)


def replace_umlauts(text: str) -> str:
    """Replace German umlauts with their corresponding letter (ä -> ae)."""
    return native.replace_umlauts(text)


def replace_large_numbers(text: str, *, rng: random.Random | None = None) -> str:
    """Replace each run of at least five digits with equally long random digits."""
    randint = random.randint if rng is None else rng.randint
    for number in native.long_numbers(text):
        replacement = "".join(str(randint(0, 9)) for _ in number)
        text = text.replace(number, replacement)
    return text


def remove_titles(name: str) -> str:
    """Remove titles such as Dr. and Prof."""
    return native.remove_titles(name)


def cutoff_leading_text(text: str, cutoff_flags: Sequence[str]) -> str:
    return native.cutoff_leading_text(text, cutoff_flags)


def cutoff_trailing_text(text: str, cutoff_flags: Sequence[str]) -> str:
    return native.cutoff_trailing_text(text, cutoff_flags)


def replace_employee_names(
    text: str,
    first_names: Sequence[str] | None,
    last_names: Sequence[str] | None,
    locale: str = "de_DE",
    *,
    fake: Faker | None = None,
) -> str:
    """Replace known employee names with fake names."""
    if fake is None:
        fake = Faker(locale=locale)
    if first_names:
        for first_name in first_names:
            if first_name and first_name in text:
                text = text.replace(first_name, fake.first_name())

    if last_names:
        for last_name in last_names:
            if last_name and last_name in text:
                text = text.replace(last_name, fake.last_name())

    return text


def anonymize_text(
    text: str,
    report_meta: Mapping[str, object],
    text_date_format: str = "%d.%m.%Y",
    lower_cut_off_flags: Sequence[str] = (),
    upper_cut_off_flags: Sequence[str] = (),
    locale: str = "de_DE",
    first_names: Sequence[str] | None = (),
    last_names: Sequence[str] | None = (),
    apply_cutoffs: bool = False,
    verbose: bool = False,
    *,
    anonymize_dates: bool = True,
    patient_pseudonym: tuple[str, str] | None = None,
) -> str:
    """
    Safer, deterministic anonymization:
    - Word-boundary, case-preserving name replacements
    - Deterministic pseudonyms per document
    - Optional deterministic date shifting (DOB, exam date)
    - Employee name replacements
    - Cutoff (upper/lower) applied early
    """
    if not text:
        logger.error("Instance passed to anonymize_text didnt contain text")
        return text

    logger.info("Instance passed to anonymize_text, starting anonymization")

    # 1) Apply cutoffs first (less work, fewer false positives later)
    if apply_cutoffs:
        if upper_cut_off_flags:
            text = cutoff_leading_text(text, upper_cut_off_flags)
        if lower_cut_off_flags:
            text = cutoff_trailing_text(text, lower_cut_off_flags)

    # Build a deterministic seed from available meta fields
    meta = TextAnonymizationMeta.model_validate(report_meta)

    seed_material = (
        "|".join(
            (getattr(meta, k) or "")
            for k in (
                "pdf_hash",
                "file_path",
                "first_name",
                "last_name",
                "casenumber",
                "examination_date",
                "dob",
            )
        )
        or text[:256]
    )  # fallback to text prefix if meta is sparse
    seed = int.from_bytes(sha256(seed_material.encode("utf-8")).digest(), "big") % (
        2**31
    )
    fake = Faker(locale=locale)
    fake.seed_instance(seed)
    rng = random.Random(seed)

    # 2) Patient names (robust, handles presence of only one of them)
    pf = meta.first_name
    pl = meta.last_name

    # Generate deterministic pseudonyms
    canonical_first_name, canonical_last_name = patient_pseudonym or (None, None)
    pseudo_pf = canonical_first_name if pf and canonical_first_name else None
    pseudo_pl = canonical_last_name if pl and canonical_last_name else None
    if pf and pseudo_pf is None:
        pseudo_pf = fake.first_name()
    if pl and pseudo_pl is None:
        pseudo_pl = fake.last_name()

    # Full names are processed before their components.
    if pf and pl:
        text = native.replace_name(text, f"{pf} {pl}", f"{pseudo_pf} {pseudo_pl}")
    if pl and pseudo_pl:
        text = native.replace_name(text, pl, pseudo_pl)
    if pf and pseudo_pf:
        text = native.replace_name(text, pf, pseudo_pf)

    ef = meta.examiner_first_name
    el = meta.examiner_last_name
    pseudo_ef = fake.first_name() if ef else None
    pseudo_el = fake.last_name() if el else None
    if ef and el:
        text = native.replace_name(text, f"{ef} {el}", f"{pseudo_ef} {pseudo_el}")
    if el and pseudo_el:
        text = native.replace_name(text, el, pseudo_el)
    if ef and pseudo_ef:
        text = native.replace_name(text, ef, pseudo_ef)

    if first_names or last_names:
        text = replace_employee_names(
            text, first_names, last_names, locale=locale, fake=fake
        )
    text = replace_large_numbers(text, rng=rng)

    if anonymize_dates:
        for value, low, high in (
            (meta.dob, -1200, -365),
            (meta.examination_date, -30, 30),
        ):
            if value and ISO_DATE_RE.match(value):
                shifted = native.shift_date_iso(value, low, high, seed_material)
                if shifted is not None:
                    original = date.fromisoformat(value)
                    replacement = date(*shifted)
                    local = original.strftime(text_date_format)
                    if local:
                        text = text.replace(
                            local, replacement.strftime(text_date_format)
                        )
                    text = text.replace(value, replacement.isoformat())

    return text
